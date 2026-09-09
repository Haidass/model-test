#!/usr/bin/env python3
"""
plot_results.py — Plot benchmark score curves with auto-zoom Y-axis.

Key improvements over the old plot_eval_curve.py:
  1. Y-axis auto-zooms to data range (with configurable padding) instead of
     a hardcoded 15-75% range. This shows detail in the actual data band.
  2. Each subplot independently auto-scales, so tasks with different score
     ranges (e.g. PIQA 64% vs ARC-Challenge 23%) each get optimal detail.
  3. Supports per-subplot manual Y overrides via config.
  4. X-axis uses tokens (B) as in the old script.
  5. Generates both per-task subplots and an all-in-one overview.
"""

import os
import sys
import json
import math
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ─── Visual styles ─────────────────────────────────────────────

TASK_STYLE = {
    "arc_easy":       {"label": "ARC-Easy",      "color": "#2196F3", "marker": "o"},
    "arc_challenge":  {"label": "ARC-Challenge",  "color": "#FF5722", "marker": "s"},
    "hellaswag":      {"label": "HellaSwag",      "color": "#4CAF50", "marker": "^"},
    "piqa":           {"label": "PIQA",           "color": "#FF9800", "marker": "v"},
    "openbookqa":     {"label": "OpenBookQA",     "color": "#795548", "marker": "P"},
    "winogrande":     {"label": "Winogrande",     "color": "#00BCD4", "marker": "X"},
    "mmlu":           {"label": "MMLU",           "color": "#E91E63", "marker": "*"},
    "average":        {"label": "Average",        "color": "#E91E63", "marker": "*"},
    "wikitext2":      {"label": "WikiText-2",     "color": "#009688", "marker": "h"},
    "blimp":          {"label": "BLiMP",          "color": "#673AB7", "marker": "p"},
    "arithmark":      {"label": "ArithMark 2.0",  "color": "#FF6F00", "marker": "H"},
    "int_index":      {"label": "Int Index",      "color": "#9C27B0", "marker": "D"},
    "csqa":           {"label": "CommonsenseQA",  "color": "#3F51B5", "marker": "<"},
    "siqa":           {"label": "SocialIQA",      "color": "#8BC34A", "marker": ">"},
    "sciq":           {"label": "SciQ",           "color": "#FFC107", "marker": "D"},
}

# Tasks where lower = better (perplexity/BPB), not accuracy
PERPLEXITY_TASKS = {"wikitext2"}

METRIC_STYLE = {
    "acc":      {"linestyle": "-",  "alpha": 0.9, "label_suffix": ""},
    "acc_norm": {"linestyle": "--", "alpha": 0.6, "label_suffix": " (norm)"},
}

MODEL_COLORS = ["#E91E63", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]
MODEL_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p"]


# ─── Auto-zoom logic ───────────────────────────────────────────

def annotate_points(ax, x_vals, y_vals, fontsize=7, offset=(0, 5), fmt="{:.1f}"):
    """Annotate each data point with its score value."""
    for x, y in zip(x_vals, y_vals):
        ax.annotate(fmt.format(y),
                    xy=(x, y),
                    xytext=offset,
                    textcoords='offset points',
                    fontsize=fontsize,
                    ha='center',
                    va='bottom',
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.15',
                              facecolor='white',
                              edgecolor='none',
                              alpha=0.7))


def compute_y_range(all_y_vals, y_min_cfg="auto", y_max_cfg="auto", padding=3.0):
    """Compute Y-axis limits from data.

    Args:
        all_y_vals: list of all y values to be plotted in this subplot
        y_min_cfg: "auto" or a float for fixed minimum
        y_max_cfg: "auto" or a float for fixed maximum
        padding: percentage points of padding above/below data range when auto

    Returns: (y_min, y_max)
    """
    vals = [v for v in all_y_vals if v is not None and not math.isnan(v)]
    if not vals:
        return 0.0, 100.0

    data_min = min(vals)
    data_max = max(vals)

    if y_min_cfg == "auto":
        y_min = data_min - padding
        # Don't go below 0
        y_min = max(0.0, y_min)
    else:
        y_min = float(y_min_cfg)

    if y_max_cfg == "auto":
        y_max = data_max + padding
        # Don't go above 100
        y_max = min(100.0, y_max)
    else:
        y_max = float(y_max_cfg)

    # Ensure minimum range of 10% so the chart isn't too squished
    if y_max - y_min < 10:
        center = (y_min + y_max) / 2
        y_min = max(0.0, center - 5)
        y_max = min(100.0, center + 5)

    return y_min, y_max


# ─── Plotting ──────────────────────────────────────────────────

def plot_subplots(model_data, output_path, tasks, metrics, plot_cfg):
    """Each task gets its own subplot with independent auto-zoom Y-axis."""
    n_tasks = len(tasks)
    models = list(model_data.keys())
    n_models = len(models)

    # Layout
    if n_tasks <= 3:
        nrows, ncols = 1, n_tasks
    elif n_tasks <= 4:
        nrows, ncols = 2, 2
    elif n_tasks <= 6:
        nrows, ncols = 2, 3
    else:
        nrows, ncols = (n_tasks + 2) // 3, 3

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    y_min_cfg = plot_cfg.get("y_min", "auto")
    y_max_cfg = plot_cfg.get("y_max", "auto")
    y_padding = plot_cfg.get("y_padding", 3.0)
    annotate = plot_cfg.get("annotate", True)

    for task_idx, task in enumerate(tasks):
        ax = axes_flat[task_idx]
        t_style = TASK_STYLE.get(task, {"label": task, "color": "#666", "marker": "o"})

        all_y_vals = []

        for model_idx, (model, data) in enumerate(model_data.items()):
            if not data:
                continue

            if n_models > 1:
                base_color = MODEL_COLORS[model_idx % len(MODEL_COLORS)]
                base_marker = MODEL_MARKERS[model_idx % len(MODEL_MARKERS)]
            else:
                base_color = t_style["color"]
                base_marker = t_style.get("marker", "o")

            for metric in metrics:
                m_style = METRIC_STYLE.get(metric, {"linestyle": "-", "alpha": 0.9, "label_suffix": ""})
                x_vals = []
                y_vals = []

                for entry in data:
                    tokens_B = entry["tokens_B"]
                    results = entry["results"]
                    if task == "int_index":
                        ii = entry.get("int_index")
                        if ii is not None:
                            x_vals.append(tokens_B)
                            y_vals.append(ii)
                    elif task in results and metric in results[task]:
                        x_vals.append(tokens_B)
                        if task in PERPLEXITY_TASKS:
                            y_vals.append(results[task][metric])
                        else:
                            y_vals.append(results[task][metric] * 100)

                if not x_vals:
                    continue

                all_y_vals.extend(y_vals)

                metric_suffix = m_style["label_suffix"]
                if n_models > 1:
                    label = f"{model}{metric_suffix}"
                else:
                    label = f"{t_style['label']}{metric_suffix}"

                ax.plot(x_vals, y_vals,
                        color=base_color,
                        marker=base_marker,
                        linestyle=m_style["linestyle"],
                        markersize=6,
                        linewidth=2,
                        label=label,
                        alpha=m_style["alpha"])

                # Annotate scores on data points
                if annotate and metric == "acc":
                    if task in PERPLEXITY_TASKS:
                        annotate_points(ax, x_vals, y_vals, fmt="{:.4f}")
                    else:
                        annotate_points(ax, x_vals, y_vals)

        # Auto-zoom Y-axis
        y_min, y_max = compute_y_range(all_y_vals, y_min_cfg, y_max_cfg, y_padding)
        ax.set_ylim(y_min, y_max)

        ax.set_title(t_style["label"], fontsize=12, fontweight='bold')
        ax.set_xlabel("Training Tokens (B)", fontsize=10)
        ax.set_ylabel("BPB (bits/byte)" if task in PERPLEXITY_TASKS else "Accuracy (%)", fontsize=10)
        if n_models > 1 or len(metrics) > 1:
            handles, labels = ax.get_legend_handles_labels()
            if labels:
                ax.legend(fontsize=8, loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    # Hide unused subplots
    for i in range(n_tasks, len(axes_flat)):
        axes_flat[i].set_visible(False)

    title = f"Benchmark Curves: {', '.join(models)}"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    dpi = plot_cfg.get("dpi", 150)
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Subplot saved: {output_path}")
    plt.close()


def plot_single(model_data, output_path, tasks, metrics, plot_cfg):
    """All tasks on a single plot with auto-zoom Y-axis."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 7))
    models = list(model_data.keys())
    n_models = len(models)

    all_y_vals = []
    y_min_cfg = plot_cfg.get("y_min", "auto")
    y_max_cfg = plot_cfg.get("y_max", "auto")
    y_padding = plot_cfg.get("y_padding", 3.0)
    annotate = plot_cfg.get("annotate", True)

    for model, data in model_data.items():
        if not data:
            continue

        for task in tasks:
            t_style = TASK_STYLE.get(task, {"label": task, "color": "#666", "marker": "o"})
            for metric in metrics:
                m_style = METRIC_STYLE.get(metric, {"linestyle": "-", "alpha": 0.9, "label_suffix": ""})
                x_vals = []
                y_vals = []

                for entry in data:
                    tokens_B = entry["tokens_B"]
                    results = entry["results"]
                    if task == "int_index":
                        ii = entry.get("int_index")
                        if ii is not None:
                            x_vals.append(tokens_B)
                            y_vals.append(ii)
                    elif task in results and metric in results[task]:
                        x_vals.append(tokens_B)
                        if task in PERPLEXITY_TASKS:
                            y_vals.append(results[task][metric])
                        else:
                            y_vals.append(results[task][metric] * 100)

                if not x_vals:
                    continue

                all_y_vals.extend(y_vals)

                metric_suffix = m_style["label_suffix"]
                if n_models > 1:
                    label = f"{model}: {t_style['label']}{metric_suffix}"
                else:
                    label = f"{t_style['label']}{metric_suffix}"

                ax.plot(x_vals, y_vals,
                        color=t_style["color"],
                        marker=t_style["marker"],
                        linestyle=m_style["linestyle"],
                        markersize=6,
                        linewidth=2,
                        label=label,
                        alpha=m_style["alpha"])

                if annotate and metric == "acc":
                    if task in PERPLEXITY_TASKS:
                        annotate_points(ax, x_vals, y_vals, fontsize=6, fmt="{:.4f}")
                    else:
                        annotate_points(ax, x_vals, y_vals, fontsize=6)

    y_min, y_max = compute_y_range(all_y_vals, y_min_cfg, y_max_cfg, y_padding)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Training Tokens (B)", fontsize=12)
    has_ppl = any(t in PERPLEXITY_TASKS for t in tasks)
    ax.set_ylabel("BPB (bits/byte)" if has_ppl else "Accuracy (%)", fontsize=12)
    ax.set_title(f"Benchmark Curves: {', '.join(models)}", fontsize=13, fontweight='bold')
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(fontsize=7, loc='lower right', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

    plt.tight_layout()
    dpi = plot_cfg.get("dpi", 150)
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Single plot saved: {output_path}")
    plt.close()


def save_json(model_data, output_path):
    """Save the parsed data as JSON alongside the plot."""
    json_path = output_path.replace('.png', '.json')
    serializable = {}
    for model, data in model_data.items():
        serializable[model] = []
        for entry in data:
            d = {
                "iter": entry["iter"],
                "tokens_B": entry["tokens_B"],
                "results": entry["results"],
            }
            if entry.get("int_index") is not None:
                d["int_index"] = entry["int_index"]
            serializable[model].append(d)
    with open(json_path, 'w') as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"JSON saved: {json_path}")


def run_plot(model_data, output_dir, tasks, metrics, plot_cfg):
    """Generate all plots (subplots + single + JSON) for the given data.

    Args:
        model_data: {model_name: [{"iter": N, "tokens_B": B, "results": {task: {acc, acc_norm, n}}}]}
        output_dir: Directory to save images
        tasks: list of task names to plot
        metrics: list of metric names ("acc", "acc_norm")
        plot_cfg: plot config dict
    """
    os.makedirs(output_dir, exist_ok=True)
    models_str = '_'.join(model_data.keys())

    # Per-task subplots
    if plot_cfg.get("separate_subplots", True):
        out = os.path.join(output_dir, f"{models_str}_subplots.png")
        plot_subplots(model_data, out, tasks, metrics, plot_cfg)

    # All-in-one single plot
    if plot_cfg.get("single_all_in_one", True):
        out = os.path.join(output_dir, f"{models_str}_all.png")
        plot_single(model_data, out, tasks, metrics, plot_cfg)

    # JSON data
    json_out = os.path.join(output_dir, f"{models_str}_results.json")
    save_json(model_data, json_out)


def run_plot_from_logs(model_names, log_dir, output_dir, tasks=None, metrics=None,
                       tokens_per_iter=524288, plot_cfg=None):
    """Convenience: parse logs and plot in one call."""
    from log_parser import scan_all_logs

    if plot_cfg is None:
        plot_cfg = {}

    if tasks is None:
        tasks = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "average"]
    if metrics is None:
        metrics = ["acc"]

    model_data = {}
    for model in model_names:
        data = scan_all_logs(model, log_dir, tokens_per_iter)
        model_data[model] = data
        if data:
            print(f"  {model}: {len(data)} checkpoints with results")
        else:
            print(f"  {model}: no results found")

    if not any(model_data.values()):
        print("Error: no eval results found.")
        return False

    run_plot(model_data, output_dir, tasks, metrics, plot_cfg)
    return True


def run_comparison(model_specs, output_dir, tasks, metrics, plot_cfg,
                    tokens_per_iter=524288):
    """Generate comparison plots for multiple models.

    Each model's logs are in a separate directory. Produces:
      - Per-benchmark comparison plots (all models on one chart)
      - Average comparison plot
      - Combined comparison plot (all benchmarks as subplots)
      - JSON data export

    Args:
        model_specs: list of (model_name, log_dir) tuples
        output_dir: directory to save comparison plots
        tasks: list of task names to plot
        metrics: list of metric names
        plot_cfg: plot config dict
        tokens_per_iter: tokens per training iteration
    """
    from log_parser import scan_all_logs

    os.makedirs(output_dir, exist_ok=True)

    # Collect data for each model from its own log directory
    model_data = {}
    for model_name, log_dir in model_specs:
        data = scan_all_logs(model_name, log_dir, tokens_per_iter)
        model_data[model_name] = data
        if data:
            print(f"  {model_name}: {len(data)} checkpoints with results")
            last = data[-1]
            print(f"    Latest: iter {last['iter']} ({last['tokens_B']:.2f}B tokens)")
        else:
            print(f"  {model_name}: no results found")

    if not any(model_data.values()):
        print("Error: no eval results found for any model.")
        return False

    models_str = '_'.join(model_data.keys())

    # Per-benchmark comparison plots (one chart per benchmark, all models)
    for task in tasks:
        out = os.path.join(output_dir, f"comparison_{task}.png")
        plot_subplots({m: d for m, d in model_data.items()}, out, [task], metrics, plot_cfg)

    # Combined comparison plot (all benchmarks as subplots)
    out = os.path.join(output_dir, "comparison_all.png")
    plot_subplots(model_data, out, tasks, metrics, plot_cfg)

    # JSON export
    json_out = os.path.join(output_dir, "comparison_results.json")
    save_json(model_data, json_out)

    print(f"\nComparison plots saved to: {output_dir}")
    return True
