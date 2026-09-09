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

# Regex for pandas summary table rows at end of eval logs:
#   "0  arc_challenge        1172  0.174915  0.224403"
#   "1       arc_easy        2376  0.379630  0.347643"
#   "2          total        3548  0.312007  0.306933"
# This is the fallback when the per-subject "acc = X/Y = Z" line is too far
# from the end of the file to be captured by the tail read.
TABLE_ROW_PATTERN = re.compile(
    r'^\s*\d+\s+(\w+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$',
    re.MULTILINE
)

# Regex for ACI-Bench JSON output:
#   "aciScore": 55.142, "priorityScore": 52.507, "linkageScore": 57.777
ACI_SCORE_PATTERN = re.compile(r'"aciScore"\s*:\s*([\d.]+)')
ACI_PRIORITY_PATTERN = re.compile(r'"priorityScore"\s*:\s*([\d.]+)')
ACI_LINKAGE_PATTERN = re.compile(r'"linkageScore"\s*:\s*([\d.]+)')
ACI_NUMQ_PATTERN = re.compile(r'"numQuestions"\s*:\s*(\d+)')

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
    "acibench": "aci",
    "csqa": "csqa",
    "siqa": "siqa",
    "sciq": "sciq",
}


def get_task_label(task):
    """Get abbreviated display label for a task."""
    return TASK_ABBREV.get(task, task)


def strip_ansi(text):
    """Remove ANSI escape sequences from text."""
    return ANSI_RE.sub('', text)


def parse_eval_log(log_path, tail_bytes=8192):
    """Parse a single eval log file, extract acc and acc_norm for each subject.

    Returns dict: {subject_name: {"acc": float, "acc_norm": float, "n": int}}
    The "total" key holds the aggregate scores.

    Optimization: eval logs can be ~770KB with 4400+ lines of per-sample INFO
    logging, but the score summary is always in the last ~2KB. We read only the
    tail of the file (configurable via tail_bytes) to avoid parsing megabytes
    of irrelevant lines. Falls back to full read if tail doesn't contain results.
    """
    if not os.path.exists(log_path):
        return {}

    file_size = os.path.getsize(log_path)
    with open(log_path, 'rb') as f:
        if file_size > tail_bytes:
            f.seek(-tail_bytes, 2)  # seek to tail_bytes from end
            raw = f.read()
        else:
            raw = f.read()
    text = raw.decode('utf-8', errors='replace')
    text = strip_ansi(text)

    results = {}
    for m in ACC_PATTERN.finditer(text):
        subject = m.group(1)
        results[subject] = {
            "acc": float(m.group(4)),
            "acc_norm": float(m.group(7)),
            "n": int(m.group(3)),
        }

    # Try acc-only pattern for subjects not yet found
    for m in ACC_ONLY_PATTERN.finditer(text):
        subject = m.group(1)
        if subject not in results:
            results[subject] = {
                "acc": float(m.group(4)),
                "acc_norm": float(m.group(4)),
                "n": int(m.group(3)),
            }

    # PPL pattern (perplexity tasks)
    for m in PPL_PATTERN.finditer(text):
        subject = m.group(1)
        ppl = float(m.group(2))
        bpb = float(m.group(3))
        n_samples = int(m.group(4))
        n_tokens = int(m.group(5))
        results[subject] = {
            "acc": bpb,
            "acc_norm": bpb,
            "n": n_tokens,
            "ppl": ppl,
            "bpb": bpb,
            "n_samples": n_samples,
        }

    # ACI-Bench: parse JSON summary
    aci_match = ACI_SCORE_PATTERN.search(text)
    if aci_match:
        aci_score = float(aci_match.group(1))
        priority_match = ACI_PRIORITY_PATTERN.search(text)
        linkage_match = ACI_LINKAGE_PATTERN.search(text)
        numq_match = ACI_NUMQ_PATTERN.search(text)
        results["total"] = {
            "acc": aci_score / 100.0,
            "acc_norm": aci_score / 100.0,
            "n": int(numq_match.group(1)) if numq_match else 0,
            "priority": float(priority_match.group(1)) if priority_match else 0.0,
            "linkage": float(linkage_match.group(1)) if linkage_match else 0.0,
        }

    # Fallback: parse pandas summary table rows for subjects not yet found.
    # The table is always at the very end of the log file (within the tail read),
    # and contains all subjects. This catches subjects whose "acc = X/Y = Z" line
    # was too far from the end to be captured by the tail read (e.g. arc_challenge
    # in arc_easy logs, where its score line is ~2400 lines before the end).
    for m in TABLE_ROW_PATTERN.finditer(text):
        subject = m.group(1)
        if subject not in results:
            results[subject] = {
                "acc": float(m.group(3)),
                "acc_norm": float(m.group(4)),
                "n": int(m.group(2)),
            }

    # Fallback: if no results found in tail, read full file (rare edge case)
    if not results and file_size > tail_bytes:
        with open(log_path, 'rb') as f:
            raw = f.read()
        text = raw.decode('utf-8', errors='replace')
        text = strip_ansi(text)
        for m in ACC_PATTERN.finditer(text):
            subject = m.group(1)
            results[subject] = {
                "acc": float(m.group(4)),
                "acc_norm": float(m.group(7)),
                "n": int(m.group(3)),
            }
        for m in ACC_ONLY_PATTERN.finditer(text):
            subject = m.group(1)
            if subject not in results:
                results[subject] = {
                    "acc": float(m.group(4)),
                    "acc_norm": float(m.group(4)),
                    "n": int(m.group(3)),
                }
        for m in PPL_PATTERN.finditer(text):
            subject = m.group(1)
            ppl = float(m.group(2))
            bpb = float(m.group(3))
            n_samples = int(m.group(4))
            n_tokens = int(m.group(5))
            results[subject] = {
                "acc": bpb,
                "acc_norm": bpb,
                "n": n_tokens,
                "ppl": ppl,
                "bpb": bpb,
                "n_samples": n_samples,
            }
        aci_match = ACI_SCORE_PATTERN.search(text)
        if aci_match:
            aci_score = float(aci_match.group(1))
            priority_match = ACI_PRIORITY_PATTERN.search(text)
            linkage_match = ACI_LINKAGE_PATTERN.search(text)
            numq_match = ACI_NUMQ_PATTERN.search(text)
            results["total"] = {
                "acc": aci_score / 100.0,
                "acc_norm": aci_score / 100.0,
                "n": int(numq_match.group(1)) if numq_match else 0,
                "priority": float(priority_match.group(1)) if priority_match else 0.0,
                "linkage": float(linkage_match.group(1)) if linkage_match else 0.0,
            }
        for m in TABLE_ROW_PATTERN.finditer(text):
            subject = m.group(1)
            if subject not in results:
                results[subject] = {
                    "acc": float(m.group(3)),
                    "acc_norm": float(m.group(4)),
                    "n": int(m.group(2)),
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
        # Multi-subject benchmarks (MMLU 57 subjects, CEval, CMMLU, etc.) only keep
        # the total/aggregate score — individual subjects are NOT expanded as
        # separate columns (would create 57+ columns in the scores table).
        MULTI_SUBJECT_TASKS = {"mmlu", "ceval", "cmmlu", "agieval", "bbh"}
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
                elif task_prefix in MULTI_SUBJECT_TASKS:
                    # Skip individual subjects for multi-subject benchmarks
                    # (e.g. MMLU's 57 subjects — only total is kept)
                    pass
                else:
                    # Per-subject scores (e.g. arc_easy/arc_challenge in arc log)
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

        # Compute Int Index: requires hellaswag, arc_easy, arc_challenge, piqa, arithmark
        # N(s,c) = 100*(s-c)/(100-c)
        # IntIdx = (N_HS + N_ARC + N_PIQA + 0.65*N_AM) / 3.65
        # All benchmarks use acc_norm(c25), PIQA uses acc_norm(c50)
        int_index = None
        required = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "arithmark"]
        if all(t in merged for t in required):
            def norm(s, c):
                return 100.0 * (s * 100 - c) / (100.0 - c)
            n_hs = norm(merged["hellaswag"]["acc_norm"], 25)
            arc_combined = (merged["arc_easy"]["acc_norm"] + merged["arc_challenge"]["acc_norm"]) / 2.0
            n_arc = norm(arc_combined, 25)
            n_piqa = norm(merged["piqa"]["acc_norm"], 50)
            n_am = norm(merged["arithmark"]["acc_norm"], 25)
            int_index = (n_hs + n_arc + n_piqa + 0.65 * n_am) / 3.65

        result_list.append({
            "iter": iter_num,
            "tokens_B": round(tokens_B, 3),
            "results": merged,
            "int_index": round(int_index, 2) if int_index is not None else None,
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
    # Int Index column (shown if any checkpoint has it)
    has_int_index = any(e.get("int_index") is not None for e in model_data)
    if has_int_index:
        header += f"  {'IntIdx':>7}"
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
        if has_int_index:
            ii = entry.get("int_index")
            row += f"  {ii:>7.2f}" if ii is not None else f"  {'—':>7}"
        lines.append(row)

    return "\n".join(lines)
