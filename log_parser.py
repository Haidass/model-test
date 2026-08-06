#!/usr/bin/env python3
"""
log_parser.py — Parse evaluation logs and extract benchmark scores.

Handles:
  - ANSI escape sequence stripping (tee output contains progress bar escapes)
  - Per-subject and total acc/acc_norm extraction
  - Checkpoint iteration number extraction from filenames
  - Multi-model log directory scanning
"""

import os
import re
import json
from collections import defaultdict

# Regex to match the eval output line:
#   "arc_easy acc = 1234/2376 = 0.5194 | acc_norm = 1234/2376 = 0.5194"
# Also matches MMLU per-subject lines like:
#   "anatomy acc = 3/5 = 0.6 | acc_norm = 3/5 = 0.6"
ACC_PATTERN = re.compile(
    r'(\w+)\s+acc\s*=\s*(\d+)/(\d+)\s*=\s*([\d.]+)'
    r'.*?acc_norm\s*=\s*(\d+)/(\d+)\s*=\s*([\d.]+)'
)

# Also match lines without acc_norm (some tasks may not have it)
ACC_ONLY_PATTERN = re.compile(
    r'(\w+)\s+acc\s*=\s*(\d+)/(\d+)\s*=\s*([\d.]+)'
)

# Regex for perplexity output:
#   "total PPL = 42.3500 | BPB = 1.234567 | avg_loss = 3.745000 | n_samples = 2891 | n_tokens = 123456 | n_bytes = 456789"
PPL_PATTERN = re.compile(
    r'(\w+)\s+PPL\s*=\s*(\S+).*?BPB\s*=\s*([\d.]+).*?n_samples\s*=\s*(\d+).*?n_tokens\s*=\s*(\d+)'
)

# ANSI escape sequences
ANSI_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')

# Abbreviated task names for compact table headers
TASK_ABBREV = {
    "arc_easy": "arc_e",
    "arc_challenge": "arc_c",
    "hellaswag": "hella",
    "piqa": "piqa",
    "openbookqa": "obqa",
    "winogrande": "wgrande",
    "mmlu": "mmlu",
    "average": "avg",
    "wikitext2": "wiki2",
    "blimp": "blimp",
    "arithmark": "arith",
}


def get_task_label(task):
    """Get abbreviated display label for a task."""
    return TASK_ABBREV.get(task, task)


def strip_ansi(text):
    """Remove ANSI escape sequences from text."""
    return ANSI_RE.sub('', text)


def parse_eval_log(log_path):
    """Parse a single eval log file, extract acc and acc_norm for each subject.

    Returns dict: {subject_name: {"acc": float, "acc_norm": float, "n": int}}
    The "total" key holds the aggregate scores.
    """
    if not os.path.exists(log_path):
        return {}

    with open(log_path, 'rb') as f:
        raw = f.read()
    text = raw.decode('utf-8', errors='replace')
    text = strip_ansi(text)

    results = {}
    for line in text.split('\n'):
        m = ACC_PATTERN.search(line)
        if m:
            subject = m.group(1)
            correct = int(m.group(2))
            total = int(m.group(3))
            acc = float(m.group(4))
            acc_norm = float(m.group(7))
            results[subject] = {
                "acc": acc,
                "acc_norm": acc_norm,
                "n": total,
            }
            continue

        # Try acc-only pattern (no acc_norm on this line)
        m2 = ACC_ONLY_PATTERN.search(line)
        if m2:
            subject = m2.group(1)
            if subject not in results:  # don't overwrite if already found with acc_norm
                results[subject] = {
                    "acc": float(m2.group(4)),
                    "acc_norm": float(m2.group(4)),  # fallback: same as acc
                    "n": int(m2.group(3)),
                }
            continue

        # Try PPL pattern (perplexity tasks)
        m3 = PPL_PATTERN.search(line)
        if m3:
            subject = m3.group(1)
            ppl = float(m3.group(2))
            bpb = float(m3.group(3))
            n_samples = int(m3.group(4))
            n_tokens = int(m3.group(5))
            results[subject] = {
                "acc": bpb,       # store BPB in "acc" field for uniform handling
                "acc_norm": bpb,   # BPB has no norm variant
                "n": n_tokens,
                "ppl": ppl,        # explicit PPL field
                "bpb": bpb,        # explicit BPB field
                "n_samples": n_samples,
            }

    return results


def parse_log_filename(fname):
    """Extract task name and iteration number from a log filename.

    Expected patterns:
      arc_easy_iter_005000.log     -> ("arc_easy", 5000)
      arc_challenge_iter_005000.log -> ("arc_challenge", 5000)
      hellaswag_iter_010000.log    -> ("hellaswag", 10000)
      piqa_iter_002000.log         -> ("piqa", 2000)

    Returns (task_name, iter_num) or None.
    """
    # Remove .log extension
    base = fname
    if base.endswith('.log'):
        base = base[:-4]

    # Skip non-result files
    if base.startswith('run_') or base.startswith('progress'):
        return None

    m = re.search(r'^(.+?)_iter_(\d+)$', base)
    if m:
        task = m.group(1)
        iter_num = int(m.group(2))
        return task, iter_num
    return None


def scan_all_logs(model_name, log_dir, tokens_per_iter=524288):
    """Scan all eval logs in a directory, return results sorted by iteration.

    Args:
        model_name: Model name (used for display/labeling only; logs are read
                    directly from log_dir, not a subdirectory).
        log_dir: Directory containing <task>_iter_<NNNNNNN>.log files.

    Returns list of dicts:
      [{"iter": 5000, "tokens_B": 2.62, "results": {task: {acc, acc_norm, n}}}]
    """
    # The log_dir itself contains the log files (each model has its own output_dir).
    # For backward compat, also check log_dir/model_name/ subdirectory.
    if os.path.isdir(os.path.join(log_dir, model_name)):
        scan_dir = os.path.join(log_dir, model_name)
    else:
        scan_dir = log_dir

    if not os.path.isdir(scan_dir):
        return []

    # Collect results per iteration
    ckpt_results = defaultdict(dict)  # {iter_num: {task_name: scores}}

    for fname in os.listdir(scan_dir):
        parsed = parse_log_filename(fname)
        if parsed is None:
            continue
        task_name, iter_num = parsed

        log_path = os.path.join(scan_dir, fname)
        scores = parse_eval_log(log_path)
        if scores:
            ckpt_results[iter_num][task_name] = scores

    # Build sorted result list
    result_list = []
    for iter_num in sorted(ckpt_results.keys()):
        task_results = ckpt_results[iter_num]
        tokens_B = iter_num * tokens_per_iter / 1e9

        # Merge results: arc_easy log contains both arc_easy and arc_challenge scores
        merged = {}
        for task_prefix, scores in task_results.items():
            for subject, score_data in scores.items():
                if subject == "total":
                    # "total" holds aggregate scores for the task.
                    # For accuracy tasks (arc, hellaswag, etc.): the per-subject
                    # entry (e.g. "arc_easy") already has the correct individual
                    # score, and total is the combined avg — don't overwrite.
                    # For perplexity tasks (wikitext2): the per-subject entry has
                    # garbage (acc=0.0) and total has bpb/ppl — must overwrite.
                    if task_prefix not in merged:
                        merged[task_prefix] = score_data
                    elif "bpb" in score_data and "bpb" not in merged[task_prefix]:
                        merged[task_prefix] = score_data
                else:
                    # Per-subject scores (e.g. MMLU subjects or arc_easy/arc_challenge)
                    if subject not in merged:
                        merged[subject] = score_data

        # Compute overall average: only when all 4 core benchmarks exist
        # (ensures comparability across checkpoints)
        avg_tasks = ["arc_easy", "arc_challenge", "hellaswag", "piqa"]
        acc_vals = [merged[t]["acc"] for t in avg_tasks if t in merged]
        norm_vals = [merged[t]["acc_norm"] for t in avg_tasks if t in merged]
        if len(acc_vals) == len(avg_tasks):
            total_n = sum(merged[t]["n"] for t in avg_tasks)
            merged["average"] = {
                "acc": sum(acc_vals) / len(acc_vals),
                "acc_norm": sum(norm_vals) / len(norm_vals),
                "n": total_n,
            }

        result_list.append({
            "iter": iter_num,
            "tokens_B": round(tokens_B, 3),
            "results": merged,
        })

    return result_list


def get_latest_scores(model_data):
    """Get the scores from the latest checkpoint in the data list."""
    if not model_data:
        return {}
    return model_data[-1]["results"]


def format_scores_table(model_data, tasks=None):
    """Format a text table of scores for all checkpoints.

    Uses abbreviated task names and combined acc/norm columns
    (e.g. "arc_e a/n" header, "52.30/45.50" data) for compact output.

    Args:
        model_data: list from scan_all_logs()
        tasks: list of task names to include (default: all)

    Returns a formatted string table.
    """
    if not model_data:
        return "No data."

    # Collect all task names
    all_tasks = set()
    for entry in model_data:
        all_tasks.update(entry["results"].keys())
    if tasks:
        all_tasks = [t for t in all_tasks if t in tasks]
    all_tasks = sorted(all_tasks)

    # Determine which tasks are perplexity (have bpb in any checkpoint)
    ppl_tasks = set()
    for entry in model_data:
        for task, r in entry["results"].items():
            if "bpb" in r:
                ppl_tasks.add(task)

    # Header — abbreviated task names, combined acc/norm columns
    header = f"{'Iter':>8}  {'Tokens(B)':>10}"
    for task in all_tasks:
        label = get_task_label(task)
        if task in ppl_tasks:
            header += f"  {label+' BPB':>12}  {label+' PPL':>10}"
        else:
            header += f"  {label+' a/n':>14}"
    lines = [header, "-" * len(header)]

    for entry in model_data:
        row = f"{entry['iter']:>8}  {entry['tokens_B']:>10.2f}"
        for task in all_tasks:
            if task in entry["results"]:
                r = entry["results"][task]
                if "bpb" in r:
                    # Perplexity task: show BPB and PPL (lower=better)
                    row += f"  {r['bpb']:>12.4f}  {r.get('ppl',0):>10.2f}"
                else:
                    # Combined acc/norm: 52.30/45.50
                    combined = f"{r['acc']*100:.2f}/{r['acc_norm']*100:.2f}"
                    row += f"  {combined:>14}"
            else:
                if task in ppl_tasks:
                    row += f"  {'—':>12}  {'—':>10}"
                else:
                    row += f"  {'—':>14}"
        lines.append(row)

    return "\n".join(lines)
