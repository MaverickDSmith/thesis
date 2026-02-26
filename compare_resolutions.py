"""
Cross-resolution comparison of compression methods.

Reads pre-computed comparison_results.json files from multiple resolution folders
and analyzes how each compression method behaves across varying voxel resolutions
(slice counts). Generates per-method trend plots and summary reports.

Usage:
    # Auto-discover: pass a base folder containing comparisons_* subdirectories
    python compare_resolutions.py data/

    # Explicit: pass comparison folders directly
    python compare_resolutions.py data/comparisons_16 data/comparisons_32 data/comparisons_64

    # Custom output directory
    python compare_resolutions.py data/ --output_dir data/cross_resolution
"""

import os
import sys
import json
import re
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Display helpers (mirrors compare_methods.py conventions)
# ---------------------------------------------------------------------------

def format_method_name(name):
    """Convert internal method names to readable display labels."""
    name_map = {
        'binary_encoder_approx': 'Binary Encoder (Approx)',
        'binary_encoder_distance': 'Binary Encoder (Distance)',
        'binary_octree_sc': 'Binary Octree + SC',
        'octree_sc': 'Octree + SC',
        'adaptive_voxel_sc': 'Adaptive Voxel + SC',
        'voxel_grid': 'Voxel Grid',
        'rle_voxel': 'RLE Voxel',
        'quantized_points': 'Quantized Points',
        'spacefilling_morton_distance': 'Morton Curve (Distance)',
        'spacefilling_morton_approx': 'Morton Curve (Approx)',
        'spacefilling_hilbert_distance': 'Hilbert Curve (Distance)',
        'spacefilling_hilbert_approx': 'Hilbert Curve (Approx)',
        'morton_points': 'Morton Curve Points',
        'hilbert_points': 'Hilbert Curve Points',
        'raw_morton_approx': 'Raw Morton (Approx)',
        'raw_morton_distance': 'Raw Morton (Distance)',
        'raw_hilbert_approx': 'Raw Hilbert (Approx)',
        'raw_hilbert_distance': 'Raw Hilbert (Distance)',
    }
    return name_map.get(name, name.replace('_', ' ').title())


def get_method_color(name):
    """Return a consistent color for each method category."""
    if name.endswith('_points') and ('morton' in name or 'hilbert' in name):
        return '#81C784'
    elif 'binary_encoder' in name:
        return '#2196F3'
    elif 'binary_octree' in name:
        return '#1565C0'
    elif 'spacefilling' in name or ('morton' in name and 'raw' not in name) or ('hilbert' in name and 'raw' not in name):
        return '#4CAF50'
    elif 'octree' in name:
        return '#FF9800'
    elif 'adaptive' in name:
        return '#9C27B0'
    elif 'voxel_grid' in name:
        return '#607D8B'
    elif 'rle' in name:
        return '#795548'
    elif 'quantized' in name:
        return '#F44336'
    elif 'raw_morton' in name:
        return '#AED581'
    elif 'raw_hilbert' in name:
        return '#66BB6A'
    else:
        return '#9E9E9E'


def get_method_marker(name):
    """Return a distinct marker per method for multi-line plots."""
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', '<', '>', 'p', 'd', '8']
    idx = hash(name) % len(markers)
    return markers[idx]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def infer_resolution(folder_path):
    """Try to extract resolution (slices) from folder name.

    Supports patterns like:
        comparisons_32, comparisons_64, my_results_16, res128, etc.

    Falls back to alphabetical ordering if no number is found.
    """
    name = Path(folder_path).name
    # Try trailing number after underscore: comparisons_32
    m = re.search(r'_(\d+)$', name)
    if m:
        return int(m.group(1))
    # Try any number in the name
    m = re.search(r'(\d+)', name)
    if m:
        return int(m.group(1))
    return None


def load_comparison_folders(folders):
    """Load comparison_results.json from each folder.

    Returns:
        dict: {resolution: {method: {...summary and class data...}}}
              sorted by resolution ascending.
    """
    data = {}
    for folder in folders:
        folder = Path(folder)
        json_path = folder / 'comparison_results.json'
        if not json_path.exists():
            print(f"  Warning: {json_path} not found, skipping.")
            continue
        res = infer_resolution(str(folder))
        if res is None:
            print(f"  Warning: cannot infer resolution from '{folder.name}', skipping.")
            continue
        with open(json_path, 'r') as f:
            data[res] = json.load(f)
        print(f"  Loaded resolution {res} from {folder.name} "
              f"({len(data[res])} methods)")
    # Sort by resolution
    return dict(sorted(data.items()))


def discover_folders(base_dir):
    """Find subdirectories starting with 'comparisons' inside base_dir."""
    base = Path(base_dir)
    folders = sorted([
        p for p in base.iterdir()
        if p.is_dir() and p.name.startswith('comparisons')
    ])
    return folders


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def gather_method_trends(resolution_data):
    """Build per-method trend data across resolutions.

    Returns:
        dict: {method_name: {
            'resolutions': [16, 32, 64],
            'compression_ratio': [...],
            'avg_chamfer': [...],
            'avg_hausdorff': [...],
            'avg_iou': [...],
            'avg_file_size': [...],
            'avg_time_per_file': [...],
            # std variants
            'chamfer_std': [...],
            'hausdorff_std': [...],
            'iou_std': [...],
        }}
    """
    resolutions = sorted(resolution_data.keys())
    # Collect all methods across all resolutions
    all_methods = set()
    for res in resolutions:
        all_methods.update(resolution_data[res].keys())

    trends = {}
    for method in sorted(all_methods):
        t = {
            'resolutions': [],
            'compression_ratio': [],
            'avg_chamfer': [],
            'avg_hausdorff': [],
            'avg_iou': [],
            'avg_file_size': [],
            'avg_time_per_file': [],
            'chamfer_std': [],
            'hausdorff_std': [],
            'iou_std': [],
        }
        for res in resolutions:
            if method not in resolution_data[res]:
                continue
            s = resolution_data[res][method].get('summary', {})
            t['resolutions'].append(res)
            t['compression_ratio'].append(s.get('compression_ratio', 0))
            t['avg_chamfer'].append(s.get('avg_chamfer_distance', 0))
            t['avg_hausdorff'].append(s.get('avg_hausdorff_distance', 0))
            t['avg_iou'].append(s.get('avg_volumetric_iou', 0))
            t['avg_file_size'].append(s.get('avg_file_size', 0))
            t['avg_time_per_file'].append(s.get('avg_time_per_file', 0))
            t['chamfer_std'].append(s.get('chamfer_std', 0))
            t['hausdorff_std'].append(s.get('hausdorff_std', 0))
            t['iou_std'].append(s.get('volumetric_iou_std', 0))
        if t['resolutions']:
            trends[method] = t
    return trends


def gather_per_class_trends(resolution_data):
    """Build per-method, per-class trend data across resolutions.

    Returns:
        dict: {method: {class_name: {
            'resolutions': [...],
            'compression_ratio': [...],
            'avg_chamfer': [...],
            'avg_iou': [...],
        }}}
    """
    resolutions = sorted(resolution_data.keys())
    # raw point cloud size formula: 2048 points * 3 coords * 4 bytes
    RAW_SIZE = 2048 * 3 * 4

    per_class = {}
    for method in sorted(set().union(*(resolution_data[r].keys() for r in resolutions))):
        per_class[method] = {}
        # collect all class names across resolutions
        class_names = set()
        for res in resolutions:
            if method in resolution_data[res]:
                class_names.update(resolution_data[res][method].get('classes', {}).keys())
        for cls in sorted(class_names):
            c = {'resolutions': [], 'compression_ratio': [], 'avg_chamfer': [], 'avg_iou': []}
            for res in resolutions:
                if method not in resolution_data[res]:
                    continue
                cls_data = resolution_data[res][method].get('classes', {}).get(cls)
                if cls_data is None:
                    continue
                total_files = (cls_data.get('train', {}).get('num_files', 0)
                               + cls_data.get('test', {}).get('num_files', 0))
                total_size = (cls_data.get('train', {}).get('total_size', 0)
                              + cls_data.get('test', {}).get('total_size', 0))
                avg_size = total_size / total_files if total_files > 0 else 0
                ratio = RAW_SIZE / avg_size if avg_size > 0 else 0
                c['resolutions'].append(res)
                c['compression_ratio'].append(ratio)
                c['avg_chamfer'].append(cls_data.get('avg_chamfer', 0))
                c['avg_iou'].append(cls_data.get('avg_iou', 0))
            if c['resolutions']:
                per_class[method][cls] = c
    return per_class


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def generate_summary_report(trends, resolution_data, output_dir):
    """Write a cross-resolution summary text report."""
    resolutions = sorted(resolution_data.keys())
    lines = []
    sep = '=' * 100
    dash = '-' * 100

    lines.append(sep)
    lines.append('CROSS-RESOLUTION COMPRESSION ANALYSIS')
    lines.append(sep)
    lines.append(f"\nResolutions compared: {', '.join(str(r) for r in resolutions)}")
    lines.append(f"Methods found: {len(trends)}\n")

    # --- Table: Compression Ratio across resolutions ---
    lines.append(dash)
    lines.append('COMPRESSION RATIO BY RESOLUTION')
    lines.append(dash)
    header = f"{'Method':<35}" + ''.join(f"{'  ' + str(r) + ' slices':>14}" for r in resolutions)
    lines.append(header)
    lines.append('-' * len(header))
    for method in sorted(trends.keys(), key=lambda m: -max(trends[m]['compression_ratio'])):
        t = trends[method]
        row = f"{format_method_name(method):<35}"
        res_map = dict(zip(t['resolutions'], t['compression_ratio']))
        for r in resolutions:
            val = res_map.get(r)
            row += f"{'  ' + f'{val:.2f}x' if val is not None else '  ---':>14}"
        lines.append(row)
    lines.append('')

    # --- Table: Chamfer Distance across resolutions ---
    lines.append(dash)
    lines.append('CHAMFER DISTANCE BY RESOLUTION')
    lines.append(dash)
    header = f"{'Method':<35}" + ''.join(f"{'  ' + str(r) + ' slices':>14}" for r in resolutions)
    lines.append(header)
    lines.append('-' * len(header))
    for method in sorted(trends.keys(), key=lambda m: min(trends[m]['avg_chamfer'])):
        t = trends[method]
        row = f"{format_method_name(method):<35}"
        res_map = dict(zip(t['resolutions'], t['avg_chamfer']))
        for r in resolutions:
            val = res_map.get(r)
            row += f"{'  ' + f'{val:.6f}' if val is not None else '  ---':>14}"
        lines.append(row)
    lines.append('')

    # --- Table: Hausdorff Distance across resolutions ---
    lines.append(dash)
    lines.append('HAUSDORFF DISTANCE BY RESOLUTION')
    lines.append(dash)
    header = f"{'Method':<35}" + ''.join(f"{'  ' + str(r) + ' slices':>14}" for r in resolutions)
    lines.append(header)
    lines.append('-' * len(header))
    for method in sorted(trends.keys(), key=lambda m: min(trends[m]['avg_hausdorff'])):
        t = trends[method]
        row = f"{format_method_name(method):<35}"
        res_map = dict(zip(t['resolutions'], t['avg_hausdorff']))
        for r in resolutions:
            val = res_map.get(r)
            row += f"{'  ' + f'{val:.6f}' if val is not None else '  ---':>14}"
        lines.append(row)
    lines.append('')

    # --- Table: Volumetric IoU across resolutions ---
    lines.append(dash)
    lines.append('VOLUMETRIC IoU BY RESOLUTION')
    lines.append(dash)
    header = f"{'Method':<35}" + ''.join(f"{'  ' + str(r) + ' slices':>14}" for r in resolutions)
    lines.append(header)
    lines.append('-' * len(header))
    for method in sorted(trends.keys(), key=lambda m: -max(trends[m]['avg_iou'])):
        t = trends[method]
        row = f"{format_method_name(method):<35}"
        res_map = dict(zip(t['resolutions'], t['avg_iou']))
        for r in resolutions:
            val = res_map.get(r)
            row += f"{'  ' + f'{val:.2%}' if val is not None else '  ---':>14}"
        lines.append(row)
    lines.append('')

    # --- Table: Avg File Size across resolutions ---
    lines.append(dash)
    lines.append('AVERAGE FILE SIZE BY RESOLUTION (bytes)')
    lines.append(dash)
    header = f"{'Method':<35}" + ''.join(f"{'  ' + str(r) + ' slices':>14}" for r in resolutions)
    lines.append(header)
    lines.append('-' * len(header))
    for method in sorted(trends.keys(), key=lambda m: min(trends[m]['avg_file_size'])):
        t = trends[method]
        row = f"{format_method_name(method):<35}"
        res_map = dict(zip(t['resolutions'], t['avg_file_size']))
        for r in resolutions:
            val = res_map.get(r)
            row += f"{'  ' + f'{val:,.0f}' if val is not None else '  ---':>14}"
        lines.append(row)
    lines.append('')

    # --- Table: Compression Speed across resolutions ---
    lines.append(dash)
    lines.append('COMPRESSION SPEED BY RESOLUTION (ms/file)')
    lines.append(dash)
    header = f"{'Method':<35}" + ''.join(f"{'  ' + str(r) + ' slices':>14}" for r in resolutions)
    lines.append(header)
    lines.append('-' * len(header))
    for method in sorted(trends.keys(), key=lambda m: min(trends[m]['avg_time_per_file'])):
        t = trends[method]
        row = f"{format_method_name(method):<35}"
        res_map = dict(zip(t['resolutions'], t['avg_time_per_file']))
        for r in resolutions:
            val = res_map.get(r)
            row += f"{'  ' + f'{val*1000:.2f}' if val is not None else '  ---':>14}"
        lines.append(row)
    lines.append('')

    # --- Scaling analysis: how metrics change with resolution ---
    lines.append(sep)
    lines.append('SCALING ANALYSIS (change from lowest to highest resolution)')
    lines.append(sep)
    lines.append('')
    lines.append(f"{'Method':<35}  {'CR change':>12}  {'CD change':>12}  {'IoU change':>12}  {'Speed change':>14}")
    lines.append('-' * 95)

    for method in sorted(trends.keys()):
        t = trends[method]
        if len(t['resolutions']) < 2:
            continue
        cr_first, cr_last = t['compression_ratio'][0], t['compression_ratio'][-1]
        cd_first, cd_last = t['avg_chamfer'][0], t['avg_chamfer'][-1]
        iou_first, iou_last = t['avg_iou'][0], t['avg_iou'][-1]
        spd_first, spd_last = t['avg_time_per_file'][0], t['avg_time_per_file'][-1]

        cr_delta = cr_last - cr_first
        cd_delta = cd_last - cd_first
        iou_delta = iou_last - iou_first
        spd_ratio = spd_last / spd_first if spd_first > 0 else float('inf')

        lines.append(
            f"{format_method_name(method):<35}"
            f"  {cr_delta:>+11.2f}x"
            f"  {cd_delta:>+12.6f}"
            f"  {iou_delta:>+11.2%}"
            f"  {spd_ratio:>13.2f}x"
        )
    lines.append('')
    lines.append('  CR change  = compression ratio increase (+ = better compression at higher res)')
    lines.append('  CD change  = Chamfer distance change (- = better fidelity at higher res)')
    lines.append('  IoU change = volumetric IoU change (+ = better overlap at higher res)')
    lines.append('  Speed change = time multiplier (>1 = slower at higher res)')

    # --- Best method per resolution ---
    lines.append('')
    lines.append(sep)
    lines.append('BEST METHOD PER RESOLUTION')
    lines.append(sep)
    for res in resolutions:
        lines.append(f"\n  Resolution: {res} slices")
        methods_at_res = resolution_data[res]
        best_cr = max(methods_at_res.items(),
                      key=lambda kv: kv[1].get('summary', {}).get('compression_ratio', 0))
        best_cd = min(methods_at_res.items(),
                      key=lambda kv: kv[1].get('summary', {}).get('avg_chamfer_distance', float('inf')))
        best_iou = max(methods_at_res.items(),
                       key=lambda kv: kv[1].get('summary', {}).get('avg_volumetric_iou', 0))
        fastest = min(methods_at_res.items(),
                      key=lambda kv: kv[1].get('summary', {}).get('avg_time_per_file', float('inf')))
        lines.append(f"    Best Compression Ratio: {format_method_name(best_cr[0])} "
                     f"({best_cr[1]['summary']['compression_ratio']:.2f}x)")
        lines.append(f"    Lowest Chamfer Dist:    {format_method_name(best_cd[0])} "
                     f"({best_cd[1]['summary']['avg_chamfer_distance']:.6f})")
        lines.append(f"    Best Volumetric IoU:    {format_method_name(best_iou[0])} "
                     f"({best_iou[1]['summary']['avg_volumetric_iou']:.2%})")
        lines.append(f"    Fastest Compression:    {format_method_name(fastest[0])} "
                     f"({fastest[1]['summary']['avg_time_per_file']*1000:.2f} ms/file)")

    lines.append('')
    lines.append(sep)

    report_path = Path(output_dir) / 'cross_resolution_summary.txt'
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    print(f"  Summary report: {report_path}")
    return report_path


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _setup_figure(title, xlabel, ylabel, figsize=(12, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    return fig, ax


def _add_legend(ax, ncol=None):
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    if ncol is None:
        ncol = max(1, len(handles) // 8 + 1)
    ax.legend(fontsize=7, ncol=ncol, loc='best', framealpha=0.9)


def plot_metric_trends(trends, metric_key, ylabel, title, output_path,
                       invert_y=False, percent=False, log_y=False,
                       show_errorbars=False, std_key=None):
    """Generic line plot: one line per method, x = resolution, y = metric."""
    fig, ax = _setup_figure(title, 'Resolution (slices)', ylabel)

    for method, t in sorted(trends.items(), key=lambda kv: -max(kv[1][metric_key])):
        xs = t['resolutions']
        ys = t[metric_key]
        if percent:
            ys = [v * 100 for v in ys]
        color = get_method_color(method)
        marker = get_method_marker(method)
        label = format_method_name(method)

        if show_errorbars and std_key and std_key in t:
            errs = t[std_key]
            if percent:
                errs = [v * 100 for v in errs]
            ax.errorbar(xs, ys, yerr=errs, color=color, marker=marker,
                        label=label, linewidth=1.5, markersize=6, capsize=3)
        else:
            ax.plot(xs, ys, color=color, marker=marker, label=label,
                    linewidth=1.5, markersize=6)

    if invert_y:
        ax.invert_yaxis()
    if log_y:
        ax.set_yscale('log')

    # Use integer ticks for resolution axis
    all_res = sorted(set(r for t in trends.values() for r in t['resolutions']))
    ax.set_xticks(all_res)
    ax.set_xticklabels([str(r) for r in all_res])

    _add_legend(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_compression_vs_fidelity_per_resolution(trends, resolution_data, output_dir):
    """Scatter: compression ratio vs Chamfer distance, one subplot per resolution."""
    resolutions = sorted(resolution_data.keys())
    n = len(resolutions)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6), squeeze=False)
    axes = axes[0]

    for i, res in enumerate(resolutions):
        ax = axes[i]
        ax.set_title(f'{res} slices', fontsize=12, fontweight='bold')
        ax.set_xlabel('Compression Ratio (x)', fontsize=10)
        if i == 0:
            ax.set_ylabel('Chamfer Distance', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')

        methods_at_res = resolution_data[res]
        for method, mdata in sorted(methods_at_res.items()):
            s = mdata.get('summary', {})
            cr = s.get('compression_ratio', 0)
            cd = s.get('avg_chamfer_distance', 0)
            color = get_method_color(method)
            marker = get_method_marker(method)
            label = format_method_name(method) if i == 0 else None
            ax.scatter(cr, cd, color=color, marker=marker, s=80,
                       label=label, edgecolors='white', linewidth=0.5, zorder=3)

    # Shared legend from first axis
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='lower center',
                   ncol=max(1, len(handles) // 3), fontsize=7,
                   bbox_to_anchor=(0.5, -0.02), framealpha=0.9)

    fig.suptitle('Compression Ratio vs Chamfer Distance by Resolution',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    path = Path(output_dir) / 'compression_vs_fidelity_by_resolution.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_file_size_growth(trends, output_dir):
    """Bar chart: file size at each resolution, grouped by method."""
    methods = sorted(trends.keys(),
                     key=lambda m: max(trends[m]['avg_file_size']))
    all_res = sorted(set(r for t in trends.values() for r in t['resolutions']))
    n_res = len(all_res)
    n_methods = len(methods)

    fig, ax = plt.subplots(figsize=(max(12, n_methods * 0.8), 7))
    bar_width = 0.8 / n_res
    x = np.arange(n_methods)

    for i, res in enumerate(all_res):
        sizes = []
        for method in methods:
            t = trends[method]
            res_map = dict(zip(t['resolutions'], t['avg_file_size']))
            sizes.append(res_map.get(res, 0))
        offset = (i - n_res / 2 + 0.5) * bar_width
        ax.bar(x + offset, sizes, bar_width, label=f'{res} slices', alpha=0.85)

    ax.set_xlabel('Method', fontsize=11)
    ax.set_ylabel('Average File Size (bytes)', fontsize=11)
    ax.set_title('File Size by Method and Resolution', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([format_method_name(m) for m in methods],
                       rotation=45, ha='right', fontsize=8)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')

    fig.tight_layout()
    path = Path(output_dir) / 'file_size_by_resolution.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_speed_scaling(trends, output_dir):
    """Line plot: compression speed (ms/file) across resolutions."""
    fig, ax = _setup_figure(
        'Compression Speed Scaling with Resolution',
        'Resolution (slices)',
        'Avg Time per File (ms)'
    )
    for method, t in sorted(trends.items(),
                            key=lambda kv: -max(kv[1]['avg_time_per_file'])):
        xs = t['resolutions']
        ys = [v * 1000 for v in t['avg_time_per_file']]
        color = get_method_color(method)
        marker = get_method_marker(method)
        ax.plot(xs, ys, color=color, marker=marker,
                label=format_method_name(method), linewidth=1.5, markersize=6)

    ax.set_yscale('log')
    all_res = sorted(set(r for t in trends.values() for r in t['resolutions']))
    ax.set_xticks(all_res)
    ax.set_xticklabels([str(r) for r in all_res])
    _add_legend(ax)
    fig.tight_layout()
    path = Path(output_dir) / 'speed_scaling.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_pareto_evolution(trends, output_dir):
    """One Pareto frontier per resolution overlaid on the same axes."""
    fig, ax = _setup_figure(
        'Pareto Frontier Evolution Across Resolutions',
        'Compression Ratio (x)',
        'Chamfer Distance'
    )
    all_res = sorted(set(r for t in trends.values() for r in t['resolutions']))
    # Use a colormap for resolution lines
    cmap = plt.cm.viridis
    res_colors = {r: cmap(i / max(1, len(all_res) - 1)) for i, r in enumerate(all_res)}

    for res in all_res:
        points = []  # (cr, cd, method)
        for method, t in trends.items():
            res_map_cr = dict(zip(t['resolutions'], t['compression_ratio']))
            res_map_cd = dict(zip(t['resolutions'], t['avg_chamfer']))
            if res in res_map_cr:
                points.append((res_map_cr[res], res_map_cd[res], method))
        if not points:
            continue

        # Sort by compression ratio and find Pareto frontier
        points.sort(key=lambda p: p[0])
        pareto = []
        best_cd = float('inf')
        for cr, cd, m in points:
            if cd < best_cd:
                pareto.append((cr, cd, m))
                best_cd = cd

        # Plot all points for this resolution
        crs = [p[0] for p in points]
        cds = [p[1] for p in points]
        ax.scatter(crs, cds, color=res_colors[res], alpha=0.3, s=30, zorder=2)

        # Plot Pareto frontier
        if len(pareto) >= 2:
            pcrs = [p[0] for p in pareto]
            pcds = [p[1] for p in pareto]
            ax.plot(pcrs, pcds, color=res_colors[res], linewidth=2,
                    marker='o', markersize=5, label=f'{res} slices', zorder=3)
        elif pareto:
            ax.scatter([pareto[0][0]], [pareto[0][1]], color=res_colors[res],
                       marker='o', s=80, label=f'{res} slices', zorder=3)

    _add_legend(ax, ncol=1)
    fig.tight_layout()
    path = Path(output_dir) / 'pareto_evolution.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_normalized_improvement(trends, output_dir):
    """Show relative improvement from lowest to highest resolution per method.

    Bars show % change in each metric.
    """
    methods_with_multi_res = {m: t for m, t in trends.items() if len(t['resolutions']) >= 2}
    if not methods_with_multi_res:
        return None

    methods = sorted(methods_with_multi_res.keys())
    n = len(methods)

    cr_changes = []
    cd_changes = []
    iou_changes = []

    for method in methods:
        t = methods_with_multi_res[method]
        cr_first, cr_last = t['compression_ratio'][0], t['compression_ratio'][-1]
        cd_first, cd_last = t['avg_chamfer'][0], t['avg_chamfer'][-1]
        iou_first, iou_last = t['avg_iou'][0], t['avg_iou'][-1]

        cr_pct = ((cr_last - cr_first) / cr_first * 100) if cr_first != 0 else 0
        cd_pct = ((cd_last - cd_first) / cd_first * 100) if cd_first != 0 else 0
        iou_pct = ((iou_last - iou_first) / iou_first * 100) if iou_first != 0 else 0

        cr_changes.append(cr_pct)
        cd_changes.append(cd_pct)
        iou_changes.append(iou_pct)

    fig, axes = plt.subplots(1, 3, figsize=(18, max(6, n * 0.35)))
    display = [format_method_name(m) for m in methods]
    y = np.arange(n)

    titles = ['Compression Ratio Change', 'Chamfer Distance Change', 'Volumetric IoU Change']
    data = [cr_changes, cd_changes, iou_changes]
    # For CR: positive = better. For CD: negative = better. For IoU: positive = better.
    good_colors = ['#4CAF50', '#4CAF50', '#4CAF50']
    bad_colors = ['#F44336', '#F44336', '#F44336']
    # CD is inverted: negative change is good
    cd_invert = [False, True, False]

    for i, (ax, vals, title, invert) in enumerate(zip(axes, data, titles, cd_invert)):
        colors = []
        for v in vals:
            if invert:
                colors.append(good_colors[i] if v < 0 else bad_colors[i])
            else:
                colors.append(good_colors[i] if v > 0 else bad_colors[i])
        ax.barh(y, vals, color=colors, edgecolor='white', linewidth=0.5, height=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(display, fontsize=8)
        ax.set_xlabel('% Change (low res → high res)', fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axvline(0, color='black', linewidth=0.8)
        ax.grid(True, alpha=0.3, axis='x', linestyle='--')

    lo = trends[methods[0]]['resolutions'][0]
    hi = trends[methods[0]]['resolutions'][-1]
    fig.suptitle(f'Relative Change from {lo} to {hi} Slices',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    path = Path(output_dir) / 'normalized_improvement.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return path


def generate_all_figures(trends, resolution_data, output_dir):
    """Generate all cross-resolution visualizations."""
    fig_dir = Path(output_dir) / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("  Generating figures...")

    # 1. Compression ratio trends
    plot_metric_trends(
        trends, 'compression_ratio', 'Compression Ratio (x)',
        'Compression Ratio Across Resolutions',
        fig_dir / 'compression_ratio_trend.png'
    )

    # 2. Chamfer distance trends
    plot_metric_trends(
        trends, 'avg_chamfer', 'Chamfer Distance',
        'Chamfer Distance Across Resolutions',
        fig_dir / 'chamfer_trend.png',
        show_errorbars=True, std_key='chamfer_std'
    )

    # 3. Hausdorff distance trends
    plot_metric_trends(
        trends, 'avg_hausdorff', 'Hausdorff Distance',
        'Hausdorff Distance Across Resolutions',
        fig_dir / 'hausdorff_trend.png',
        show_errorbars=True, std_key='hausdorff_std'
    )

    # 4. Volumetric IoU trends
    plot_metric_trends(
        trends, 'avg_iou', 'Volumetric IoU (%)',
        'Volumetric IoU Across Resolutions',
        fig_dir / 'iou_trend.png',
        percent=True, show_errorbars=True, std_key='iou_std'
    )

    # 5. File size grouped bar chart
    plot_file_size_growth(trends, fig_dir)

    # 6. Speed scaling
    plot_speed_scaling(trends, fig_dir)

    # 7. Compression vs fidelity per resolution (scatter subplots)
    plot_compression_vs_fidelity_per_resolution(trends, resolution_data, fig_dir)

    # 8. Pareto frontier evolution
    plot_pareto_evolution(trends, fig_dir)

    # 9. Normalized improvement bar chart
    plot_normalized_improvement(trends, fig_dir)

    print(f"  Figures saved to {fig_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Cross-resolution comparison of compression methods.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  # Auto-discover comparisons_* folders under data/
  python compare_resolutions.py data/

  # Explicit folders
  python compare_resolutions.py data/comparisons_16 data/comparisons_32 data/comparisons_64

  # Custom output
  python compare_resolutions.py data/ --output_dir results/cross_resolution
"""
    )
    parser.add_argument(
        'folders', nargs='+',
        help='Either a single base directory (auto-discovers comparisons_* subdirs) '
             'or multiple comparison directories directly.'
    )
    parser.add_argument(
        '--output_dir', '-o', default=None,
        help='Output directory for report and figures. '
             'Defaults to <base_dir>/cross_resolution or ./cross_resolution.'
    )

    args = parser.parse_args()

    # Determine comparison folders
    if len(args.folders) == 1:
        base = Path(args.folders[0])
        if base.is_dir() and not (base / 'comparison_results.json').exists():
            # Auto-discover mode
            folders = discover_folders(base)
            if not folders:
                print(f"Error: no comparisons_* directories found in {base}")
                sys.exit(1)
            print(f"Auto-discovered {len(folders)} comparison folders in {base}:")
            for f in folders:
                print(f"  {f.name}")
            default_output = base / 'cross_resolution'
        else:
            # Single comparison folder passed directly
            folders = [base]
            default_output = base.parent / 'cross_resolution'
    else:
        folders = [Path(f) for f in args.folders]
        # Default output beside the first folder's parent
        default_output = folders[0].parent / 'cross_resolution'

    output_dir = Path(args.output_dir) if args.output_dir else default_output
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading comparison data...")
    resolution_data = load_comparison_folders(folders)

    if len(resolution_data) < 2:
        print(f"Error: need at least 2 resolutions for cross-resolution analysis, "
              f"found {len(resolution_data)}.")
        sys.exit(1)

    print(f"\nAnalyzing {len(resolution_data)} resolutions: "
          f"{list(resolution_data.keys())}")

    trends = gather_method_trends(resolution_data)
    print(f"Tracking {len(trends)} methods across resolutions.")

    print(f"\nGenerating outputs to {output_dir}/")
    generate_summary_report(trends, resolution_data, output_dir)
    generate_all_figures(trends, resolution_data, output_dir)

    # Save raw trend data as JSON for further analysis
    json_path = output_dir / 'cross_resolution_data.json'
    json_data = {}
    for method, t in trends.items():
        json_data[method] = {
            'display_name': format_method_name(method),
            'resolutions': t['resolutions'],
            'compression_ratio': t['compression_ratio'],
            'avg_chamfer_distance': t['avg_chamfer'],
            'avg_hausdorff_distance': t['avg_hausdorff'],
            'avg_volumetric_iou': t['avg_iou'],
            'avg_file_size': t['avg_file_size'],
            'avg_time_per_file': t['avg_time_per_file'],
        }
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"  Trend data: {json_path}")

    print("\nDone.")


if __name__ == '__main__':
    main()
