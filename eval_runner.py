#!/usr/bin/env python3
"""
eval_runner.py — Parallel checkpoint evaluation on NPU.

Each NPU runs checkpoints in round-robin assignment. Results are written
as per-task log files in the output directory, matching the format expected
by log_parser.py.

This module is called by run.py and handles:
  1. Checkpoint discovery and filtering
  2. Skip-existing logic
  3. Parallel NPU dispatch (subprocess per NPU)
  4. Real-time progress monitoring
"""

import os
import sys
import time
import subprocess
import tempfile
import shutil
from pathlib import Path

from config import (
    MINDSPEED_ROOT,
    EVAL_ENTRY,
    BENCHMARK_DATA,
    TASK_GROUPS,
    DOCKER_CONTAINER,
    DOCKER_ENV,
    resolve_model_args,
)


def discover_checkpoints(checkpoint_dir, step=None, output_dir=None, benchmarks=None,
                          skip_existing=True, min_iter=None):
    """Find all checkpoints in the model directory, filtered by step and min_iter.

    Args:
        checkpoint_dir: Directory containing iter_XXXXXXX subdirs
        step: If set, only include checkpoints where iter_num % step == 0.
              If None, include ALL checkpoints.
              The latest checkpoint is always included.
        output_dir: Directory for eval logs (used for skip_existing check)
        benchmarks: List of benchmark names to check for existing results
        skip_existing: If True, skip checkpoints that already have results for all benchmarks
        min_iter: If set, only include checkpoints where iter_num > min_iter.
                  Useful for re-evaluating after resuming training from a checkpoint.

    Returns: list of (iter_name, iter_num, ckpt_path) tuples
    """
    import re

    iter_pattern = re.compile(r'^iter_(\d+)$')
    checkpoints = []

    # Get latest iteration (always include it even if step doesn't match)
    latest_file = os.path.join(checkpoint_dir, "latest_checkpointed_iteration.txt")
    latest_iter = None
    if os.path.exists(latest_file):
        try:
            with open(latest_file) as f:
                latest_iter = int(f.read().strip())
        except (ValueError, IOError):
            pass

    for name in sorted(os.listdir(checkpoint_dir)):
        m = iter_pattern.match(name)
        if not m:
            continue
        iter_num = int(m.group(1))
        ckpt_path = os.path.join(checkpoint_dir, name)

        # Step filter
        if step is not None and step > 0:
            if iter_num % step != 0 and iter_num != latest_iter:
                continue

        # Min iter filter (only evaluate checkpoints after min_iter)
        if min_iter is not None and iter_num <= min_iter:
            continue

        # Skip existing
        if skip_existing and output_dir and benchmarks:
            all_done = True
            for b in benchmarks:
                # arc_easy and arc_challenge share a log file
                log_key = "arc_easy" if b in ("arc_easy", "arc_challenge") else b
                log_file = os.path.join(output_dir, f"{log_key}_iter_{iter_num:07d}.log")
                if not os.path.exists(log_file):
                    all_done = False
                    break
                # Check if log has results
                if not _log_has_results(log_file):
                    all_done = False
                    break
            if all_done:
                continue

        checkpoints.append((name, iter_num, ckpt_path))

    return checkpoints


def _log_has_results(log_path):
    """Check if a log file contains evaluation results."""
    if not os.path.exists(log_path):
        return False
    try:
        with open(log_path, 'rb') as f:
            raw = f.read()
        text = raw.decode('utf-8', errors='replace')
        # Strip ANSI
        import re
        text = re.sub(r'\x1b\[[0-9;]*[a-zA-Z]', '', text)
        return 'total acc' in text or 'total PPL' in text
    except Exception:
        return False


def build_eval_command(ckpt_path, iter_num, benchmarks, npu_id, eval_batch_size,
                       preset_name, num_fewshot=0, master_port=7000, model_overrides=None):
    """Build the full bash command to run evaluation for one checkpoint.

    The command:
      1. Creates a temp dir with symlinks to avoid checkpoint iteration drift
      2. Sets NPU visibility
      3. Runs evaluation.py for each task sequentially

    Returns: (bash_command, expected_log_files)
    """
    iter_name = f"iter_{iter_num:07d}"

    # Create temp dir for checkpoint resolution
    tmp_dir = f"/tmp/eval_{iter_name}_npu{npu_id}"

    # Build task list with data paths
    task_args = []
    for b in benchmarks:
        if b not in BENCHMARK_DATA:
            continue
        data_path = BENCHMARK_DATA[b]
        task_name = f"{b}_ll"  # loglikelihood task
        task_args.append((b, task_name, data_path))

    # Build model args
    model_args = resolve_model_args(preset_name, model_overrides)

    # Build the full script
    # Note: use `set -o pipefail` (NOT `set -uo pipefail`) because Ascend's
    # set_env.sh references unset LD_LIBRARY_PATH which triggers -u errors.
    lines = [
        f"set -o pipefail",
        DOCKER_ENV,
        # Create temp dir for checkpoint isolation
        f"rm -rf {tmp_dir}",
        f"mkdir -p {tmp_dir}",
        f"ln -s {ckpt_path} {tmp_dir}/{iter_name}",
        f"echo {iter_num} > {tmp_dir}/latest_checkpointed_iteration.txt",
        f"trap 'rm -rf {tmp_dir}' EXIT",
        "",
        f"export ASCEND_RT_VISIBLE_DEVICES={npu_id}",
        f"export MASTER_ADDR=localhost",
        f"export MASTER_PORT={master_port}",
        "",
        f"cd {MINDSPEED_ROOT}",
    ]

    for task_idx, (task_display, task_name, data_path) in enumerate(task_args):
        # Sequential port per task to avoid hash collisions
        # (arc_easy_ll and wikitext2_ll both hash to 50 under sum(ord)%100)
        port = master_port + task_idx + 1
        # Per-task log file (relative to MINDSPEED_ROOT since we cd there)
        task_log = f"logs/eval_143M_{task_display}_{iter_name}_npu{npu_id}.log"
        lines.append(f"echo '--- Running {task_display} ---'")
        lines.append(f"export MASTER_PORT={port}")
        lines.append(
            f"torchrun --nproc_per_node 1 --nnodes 1 --node_rank 0 "
            f"--master_addr localhost --master_port {port} "
            f"{EVAL_ENTRY} "
            f"--no-chat-template "
            f"--task-data-path {data_path} "
            f"--task {task_name} "
            f"--num-fewshot {num_fewshot} "
            f"--evaluation-batch-size {eval_batch_size} "
            f"--use-mcore-models "
            f"--tensor-model-parallel-size 1 "
            f"--pipeline-model-parallel-size 1 "
            f"--expert-model-parallel-size 1 "
            f"--load {tmp_dir} "
            f"{model_args} "
            f"2>&1 | tee {task_log}"
        )
        lines.append("")

    script = "\n".join(lines)

    return script


def run_eval_for_checkpoint(ckpt_path, iter_num, benchmarks, npu_id, eval_batch_size,
                            preset_name, output_dir, model_name, num_fewshot=0,
                            master_port_base=7000, model_overrides=None):
    """Run evaluation for a single checkpoint on a specific NPU.

    Runs inside the Docker container. Saves logs to output_dir.
    """
    iter_name = f"iter_{iter_num:07d}"
    script = build_eval_command(
        ckpt_path, iter_num, benchmarks, npu_id, eval_batch_size,
        preset_name, num_fewshot, master_port_base + npu_id, model_overrides
    )

    # Write script to a shared location (visible inside Docker container)
    # Use the project directory which is mounted in the container
    tmp_scripts = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".tmp")
    os.makedirs(tmp_scripts, exist_ok=True)
    script_path = os.path.join(tmp_scripts, f"eval_{iter_name}_npu{npu_id}.sh")

    with open(script_path, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write(script)

    # Run inside docker; output to run log
    run_log = os.path.join(output_dir, f"run_{iter_name}_npu{npu_id}.log")

    docker_cmd = (
        f"docker exec verl bash {script_path} > {run_log} 2>&1"
    )

    result = subprocess.run(docker_cmd, shell=True, capture_output=True, text=True, timeout=3600)

    # Move per-task logs from MindSpeed logs dir to output_dir
    msllm_logs = os.path.join(MINDSPEED_ROOT, "logs")
    for b in benchmarks:
        log_key = "arc_easy" if b in ("arc_easy", "arc_challenge") else b
        src = os.path.join(msllm_logs, f"eval_143M_{b}_{iter_name}_npu{npu_id}.log")
        dst = os.path.join(output_dir, f"{log_key}_iter_{iter_num:07d}.log")
        if os.path.exists(src):
            shutil.move(src, dst)

    # Cleanup script
    try:
        os.remove(script_path)
    except OSError:
        pass

    return result.returncode == 0


def run_parallel_eval(cfg, output_dir, model_name):
    """Run parallel evaluation across all checkpoints using multiple NPUs.

    Each NPU gets a round-robin subset of checkpoints.
    Monitors progress and prints real-time updates.
    """
    rt = cfg["runtime"]
    num_npus = rt["num_npus"]
    npu_start = rt["npu_start"]
    step = rt["step"]
    min_iter = rt.get("min_iter")
    eval_batch = rt["eval_batch_size"]
    skip_existing = rt["skip_existing"]
    tokens_per_iter = rt["tokens_per_iter"]
    num_fewshot = rt["num_fewshot"]
    port_base = rt.get("master_port_base", 7000)

    model = cfg["model"]
    preset = model["preset"]
    ckpt_dir = model["checkpoint_dir"]
    model_overrides = model.get("overrides", {})

    benchmarks = cfg["benchmarks"]

    os.makedirs(output_dir, exist_ok=True)

    # Discover checkpoints
    checkpoints = discover_checkpoints(
        ckpt_dir, step, output_dir, benchmarks, skip_existing, min_iter
    )

    total = len(checkpoints)
    if total == 0:
        print("No checkpoints to evaluate (all may already have results).")
        return True

    print("=" * 60)
    print("Parallel Checkpoint Evaluation")
    print(f"  Model:       {model_name} ({ckpt_dir})")
    print(f"  Preset:      {preset}")
    print(f"  Benchmarks:  {', '.join(benchmarks)}")
    print(f"  NPUs:        {npu_start}-{npu_start + num_npus - 1} ({num_npus} parallel)")
    print(f"  Step:        {'all' if step is None else f'every {step} iters'}")
    print(f"  Batch size:  {eval_batch}")
    print(f"  Checkpoints: {total}")
    print(f"  Output dir:  {output_dir}")
    print("=" * 60)
    print()

    # Assign checkpoints to NPUs (round-robin)
    assignments = [[] for _ in range(num_npus)]
    for idx, (name, iter_num, path) in enumerate(checkpoints):
        npu_idx = idx % num_npus
        assignments[npu_idx].append((name, iter_num, path))

    for i, assigned in enumerate(assignments):
        npu_id = npu_start + i
        print(f"  NPU {npu_id}: {len(assigned)} checkpoints")

    print()
    print("Starting parallel evaluation...")
    print()

    # Launch parallel processes
    import concurrent.futures
    import threading

    progress_lock = threading.Lock()
    completed = [0]  # mutable counter
    failed = [0]
    skipped = [0]
    results_detail = []  # list of (iter_name, tokens_B, scores_str)

    def worker(npu_idx, assigned):
        npu_id = npu_start + npu_idx
        local_results = []
        for name, iter_num, ckpt_path in assigned:
            # Check skip again (in case another worker just completed it)
            if skip_existing:
                all_done = True
                for b in benchmarks:
                    log_key = "arc_easy" if b in ("arc_easy", "arc_challenge") else b
                    log_file = os.path.join(output_dir, f"{log_key}_iter_{iter_num:07d}.log")
                    if not _log_has_results(log_file):
                        all_done = False
                        break
                if all_done:
                    with progress_lock:
                        skipped[0] += 1
                        completed[0] += 1
                        tokens_B = iter_num * tokens_per_iter / 1e9
                        print(f"  [{completed[0]}/{total}] SKIP {name} ({tokens_B:.2f}B tokens) — already has results")
                    continue

            tokens_B = iter_num * tokens_per_iter / 1e9
            print(f"  [NPU {npu_id}] START {name} ({tokens_B:.2f}B tokens)")

            success = run_eval_for_checkpoint(
                ckpt_path, iter_num, benchmarks, npu_id, eval_batch,
                preset, output_dir, model_name, num_fewshot,
                port_base + npu_id * 10, model_overrides
            )

            # Extract scores from logs
            scores_str = ""
            for b in benchmarks:
                log_key = "arc_easy" if b in ("arc_easy", "arc_challenge") else b
                log_file = os.path.join(output_dir, f"{log_key}_iter_{iter_num:07d}.log")
                if os.path.exists(log_file):
                    from log_parser import parse_eval_log
                    results = parse_eval_log(log_file)
                    if "total" in results:
                        r = results["total"]
                        if "bpb" in r:
                            # Perplexity task: show BPB (lower=better) and PPL
                            scores_str += f"  {b}=BPB {r['bpb']:.4f} PPL {r.get('ppl', 0):.2f}"
                        else:
                            acc = r["acc"]
                            scores_str += f"  {b}={acc*100:.1f}%"

            with progress_lock:
                completed[0] += 1
                if success:
                    print(f"  [{completed[0]}/{total}] DONE {name} ({tokens_B:.2f}B tokens){scores_str}")
                else:
                    failed[0] += 1
                    print(f"  [{completed[0]}/{total}] FAIL {name} ({tokens_B:.2f}B tokens)")

                local_results.append((name, tokens_B, scores_str, success))

        return local_results

    # Run workers in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_npus) as executor:
        futures = []
        for npu_idx in range(num_npus):
            if not assignments[npu_idx]:
                continue
            f = executor.submit(worker, npu_idx, assignments[npu_idx])
            futures.append(f)

        # Wait for all to complete
        concurrent.futures.wait(futures)

    # Final summary
    print()
    print("=" * 60)
    print("Evaluation Complete!")
    print(f"  Total:     {total}")
    print(f"  Done:      {completed[0] - failed[0] - skipped[0]}")
    print(f"  Skipped:   {skipped[0]}")
    print(f"  Failed:    {failed[0]}")
    print(f"  Output:    {output_dir}")
    print("=" * 60)

    return failed[0] == 0
