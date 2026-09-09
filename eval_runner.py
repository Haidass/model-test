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
    MODEL_PRESETS,
    resolve_model_args,
)

# ============================================================
# Task duration estimates for LPT scheduling (seconds)
# ============================================================
# Used to sort tasks by estimated duration (longest first) for
# better load balancing. Only relative order matters.
# Based on 143M model, batch=32, no training contention.
TASK_DURATION_ESTIMATES = {
    "blimp": 536,
    "wikitext2": 466,
    "mmlu": 300,
    "agieval": 200,
    "hellaswag": 154,
    "arc_easy": 47,
    "winogrande": 30,
    "openbookqa": 20,
    "piqa": 19,
    "arithmark": 11,
    "acibench": 1500,
    "csqa": 15,
    "siqa": 25,
    "sciq": 30,
}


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

        # Min iter filter (only evaluate checkpoints >= min_iter)
        if min_iter is not None and iter_num < min_iter:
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
        return 'total acc' in text or 'total PPL' in text or 'aciScore' in text
    except Exception:
        return False


def discover_tasks(checkpoint_dir, step=None, output_dir=None, benchmarks=None,
                   skip_existing=True, min_iter=None):
    """Discover all (ckpt, benchmark) task pairs to evaluate.

    Per-benchmark skip_existing: only generates tasks for benchmarks that
    don't already have results. This enables granular recovery — if a
    checkpoint has 5/6 benchmarks done, only the missing one is re-run.

    Returns: list of (iter_name, iter_num, ckpt_path, benchmark) tuples
    """
    # Get all checkpoints matching step/min_iter filters
    # (skip_existing handled per-benchmark here, not per-ckpt)
    checkpoints = discover_checkpoints(
        checkpoint_dir, step, None, None, skip_existing=False, min_iter=min_iter
    )

    tasks = []
    for name, iter_num, ckpt_path in checkpoints:
        for b in benchmarks:
            if skip_existing and output_dir:
                log_key = "arc_easy" if b in ("arc_easy", "arc_challenge") else b
                log_file = os.path.join(output_dir, f"{log_key}_iter_{iter_num:07d}.log")
                if os.path.exists(log_file) and _log_has_results(log_file):
                    continue
            tasks.append((name, iter_num, ckpt_path, b))

    return tasks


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


def build_acibench_command(ckpt_path, iter_num, npu_id, preset_name,
                           master_port=7000, model_overrides=None,
                           acibench_limit=500):
    """Build bash command for ACI-Bench evaluation.

    Uses torchrun + evaluation_acibench.py (same pattern as other benchmarks).
    Loads Megatron checkpoint directly — no HF conversion.
    Registers forward hooks on attention layers to capture attention_probs.

    Returns: bash script string
    """
    iter_name = f"iter_{iter_num:07d}"
    tmp_dir = f"/tmp/eval_{iter_name}_npu{npu_id}"

    model_args = resolve_model_args(preset_name, model_overrides)
    data_path = BENCHMARK_DATA["acibench"]
    task_log = f"logs/eval_143M_acibench_{iter_name}_npu{npu_id}.log"
    eval_entry = os.path.join(MINDSPEED_ROOT, "evaluation_acibench.py")

    lines = [
        "set -o pipefail",
        DOCKER_ENV,
        # Create temp dir for checkpoint isolation (same as standard eval)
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
        f"mkdir -p logs",
        f"echo '--- Running ACI-Bench (Megatron checkpoint, no conversion) ---'",
        (
            f"torchrun --nproc_per_node 1 --nnodes 1 --node_rank 0 "
            f"--master_addr localhost --master_port {master_port} "
            f"{eval_entry} "
            f"--no-chat-template "
            f"--task-data-path {data_path} "
            f"--task acibench_ll "
            f"--acibench-limit {acibench_limit} "
            f"--acibench-max-length 256 "
            f"--use-mcore-models "
            f"--tensor-model-parallel-size 1 "
            f"--pipeline-model-parallel-size 1 "
            f"--expert-model-parallel-size 1 "
            f"--load {tmp_dir} "
            f"{model_args} "
            f"2>&1 | tee {task_log}"
        ),
    ]

    return "\n".join(lines)


def build_single_task_command(ckpt_path, iter_num, benchmark, npu_id, eval_batch_size,
                             preset_name, num_fewshot=0, master_port=7000, model_overrides=None):
    """Build the bash command to run evaluation for a single (ckpt, benchmark) task.

    Unlike build_eval_command which loops over all benchmarks, this builds
    exactly one torchrun invocation. Used by the task-queue dispatcher.

    Returns: bash script string
    """
    iter_name = f"iter_{iter_num:07d}"
    tmp_dir = f"/tmp/eval_{iter_name}_npu{npu_id}"

    if benchmark not in BENCHMARK_DATA:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    # ACI-Bench uses a different evaluation path (HF conversion + attention harness)
    if benchmark == "acibench":
        return build_acibench_command(
            ckpt_path, iter_num, npu_id, preset_name,
            master_port, model_overrides
        )

    data_path = BENCHMARK_DATA[benchmark]
    task_name = f"{benchmark}_ll"

    model_args = resolve_model_args(preset_name, model_overrides)
    task_log = f"logs/eval_143M_{benchmark}_{iter_name}_npu{npu_id}.log"

    # Build the torchrun command as a reusable string with port parameter.
    # Retry up to 3 times with port+1 each retry to handle stale TCPStore
    # servers from previous crashed torchrun processes ("nonce" errors).
    torchrun_cmd = (
        f"torchrun --nproc_per_node 1 --nnodes 1 --node_rank 0 "
        f"--master_addr localhost --master_port $RUN_PORT "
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
        f"{model_args}"
    )

    lines = [
        "set -o pipefail",
        DOCKER_ENV,
        f"rm -rf {tmp_dir}",
        f"mkdir -p {tmp_dir}",
        f"ln -s {ckpt_path} {tmp_dir}/{iter_name}",
        f"echo {iter_num} > {tmp_dir}/latest_checkpointed_iteration.txt",
        f"trap 'rm -rf {tmp_dir}' EXIT",
        "",
        f"export ASCEND_RT_VISIBLE_DEVICES={npu_id}",
        f"export MASTER_ADDR=localhost",
        "",
        f"cd {MINDSPEED_ROOT}",
        f"echo '--- Running {benchmark} ---'",
        "",
        "# Retry loop: stale TCPStore servers from previous runs can cause",
        "# 'nonce == returnedNonce' crashes. Retry with port+1 to sidestep.",
        f"for attempt in 1 2 3; do",
        f"  RUN_PORT=$(( {master_port} + attempt - 1 ))",
        f"  export MASTER_PORT=$RUN_PORT",
        f"  {torchrun_cmd} 2>&1 | tee {task_log}",
        f"  rc=${{PIPESTATUS[0]}}",
        f"  if [ $rc -eq 0 ]; then break; fi",
        f"  echo \"Attempt $attempt failed (port $RUN_PORT, rc=$rc), retrying...\"",
        f"  sleep 3",
        f"done",
        f"exit $rc",
    ]

    return "\n".join(lines)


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


def run_single_task(ckpt_path, iter_num, benchmark, npu_id, eval_batch_size,
                    preset_name, output_dir, num_fewshot=0,
                    master_port=7000, model_overrides=None):
    """Run evaluation for a single (ckpt, benchmark) task on a specific NPU.

    Builds and executes one torchrun invocation. Saves the result log
    to output_dir. Used by the task-queue dispatcher.
    """
    iter_name = f"iter_{iter_num:07d}"
    script = build_single_task_command(
        ckpt_path, iter_num, benchmark, npu_id, eval_batch_size,
        preset_name, num_fewshot, master_port, model_overrides
    )

    # Write script to a shared location (visible inside Docker container)
    tmp_scripts = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".tmp")
    os.makedirs(tmp_scripts, exist_ok=True)
    script_path = os.path.join(tmp_scripts, f"eval_{iter_name}_{benchmark}_npu{npu_id}.sh")

    with open(script_path, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write(script)

    # Run inside docker; output to run log
    run_log = os.path.join(output_dir, f"run_{iter_name}_{benchmark}_npu{npu_id}.log")
    docker_cmd = f"docker exec verl bash {script_path} > {run_log} 2>&1"

    # ACI-Bench needs longer timeout (checkpoint conversion + attention eval)
    timeout = 7200 if benchmark == "acibench" else 3600
    result = subprocess.run(docker_cmd, shell=True, capture_output=True, text=True, timeout=timeout)

    # Move per-task log from MindSpeed logs dir to output_dir
    msllm_logs = os.path.join(MINDSPEED_ROOT, "logs")
    log_key = "arc_easy" if benchmark in ("arc_easy", "arc_challenge") else benchmark
    src = os.path.join(msllm_logs, f"eval_143M_{benchmark}_{iter_name}_npu{npu_id}.log")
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
                    if log_key == "arc_easy":
                        # arc_easy log contains both arc_easy and arc_challenge
                        for sub in ("arc_easy", "arc_challenge"):
                            if sub in results:
                                r = results[sub]
                                scores_str += f"  {sub}: acc={r['acc']*100:.1f}% acc_norm={r.get('acc_norm',0)*100:.1f}%"
                    elif "total" in results:
                        r = results["total"]
                        if "bpb" in r:
                            # Perplexity task: show BPB (lower=better) and PPL
                            scores_str += f"  {b}=BPB {r['bpb']:.4f} PPL {r.get('ppl', 0):.2f}"
                        else:
                            scores_str += f"  {b}: acc={r['acc']*100:.1f}% acc_norm={r.get('acc_norm',0)*100:.1f}%"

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


def run_parallel_eval_queue(cfg, output_dir, model_name):
    """Run parallel evaluation using a (ckpt, benchmark) task queue.

    Each NPU pulls tasks from a shared queue. When one task finishes,
    the NPU immediately picks up the next available task. Tasks are
    sorted by estimated duration (LPT scheduling) for better load
    balancing — long tasks (BLiMP, WikiText2) are started first so
    short tasks fill in the gaps.

    Key differences from run_parallel_eval:
    - Task granularity: (ckpt, benchmark) instead of (ckpt, all benchmarks)
    - Per-benchmark skip_existing: granular recovery from partial failures
    - Dynamic work stealing: no NPU sits idle while others are still busy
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

    # Discover all (ckpt, benchmark) tasks with per-benchmark skip
    tasks = discover_tasks(
        ckpt_dir, step, output_dir, benchmarks, skip_existing, min_iter
    )

    total = len(tasks)
    if total == 0:
        print("No tasks to evaluate (all may already have results).")
        return True

    # Sort by estimated duration (longest first) for LPT scheduling
    tasks.sort(key=lambda t: TASK_DURATION_ESTIMATES.get(t[3], 60), reverse=True)

    # Count unique checkpoints
    unique_ckpts = len(set(t[1] for t in tasks))

    print("=" * 60)
    print("Parallel Task Queue Evaluation")
    print(f"  Model:       {model_name} ({ckpt_dir})")
    print(f"  Preset:      {preset}")
    print(f"  Benchmarks:  {', '.join(benchmarks)}")
    print(f"  NPUs:        {npu_start}-{npu_start + num_npus - 1} ({num_npus} parallel)")
    print(f"  Step:        {'all' if step is None else f'every {step} iters'}")
    print(f"  Batch size:  {eval_batch}")
    print(f"  Total tasks: {total} ({unique_ckpts} ckpts x {len(benchmarks)} benchmarks)")
    print(f"  Output dir:  {output_dir}")
    print("=" * 60)
    print()

    # Build shared task queue
    import queue
    import threading
    import concurrent.futures

    task_queue = queue.Queue()
    for task in tasks:
        task_queue.put(task)

    progress_lock = threading.Lock()
    completed = [0]
    failed = [0]
    skipped = [0]

    def worker(npu_idx):
        npu_id = npu_start + npu_idx
        task_counter = 0

        while True:
            try:
                task = task_queue.get_nowait()
            except queue.Empty:
                break

            name, iter_num, ckpt_path, benchmark = task

            # Check skip again (in case another worker just completed it)
            if skip_existing:
                log_key = "arc_easy" if benchmark in ("arc_easy", "arc_challenge") else benchmark
                log_file = os.path.join(output_dir, f"{log_key}_iter_{iter_num:07d}.log")
                if os.path.exists(log_file) and _log_has_results(log_file):
                    with progress_lock:
                        skipped[0] += 1
                        completed[0] += 1
                        tokens_B = iter_num * tokens_per_iter / 1e9
                        print(f"  [{completed[0]}/{total}] SKIP {name}/{benchmark} ({tokens_B:.2f}B tokens)")
                    task_queue.task_done()
                    continue

            # Rotating port per task to avoid TCPStore TIME_WAIT collisions.
            # Each NPU has 9 ports (offsets 1-9); cycling ensures the same
            # port isn't reused within 9 tasks (>60s at min 11s/task, safe
            # vs TCP TIME_WAIT of 60s). Fixes "nonce == returnedNonce" crash.
            port = port_base + npu_id * 10 + 1 + (task_counter % 9)
            task_counter += 1

            tokens_B = iter_num * tokens_per_iter / 1e9
            print(f"  [NPU {npu_id}] START {name}/{benchmark} ({tokens_B:.2f}B tokens)")

            success = run_single_task(
                ckpt_path, iter_num, benchmark, npu_id, eval_batch,
                preset, output_dir, num_fewshot, port, model_overrides
            )

            # Extract score from log
            scores_str = ""
            log_key = "arc_easy" if benchmark in ("arc_easy", "arc_challenge") else benchmark
            log_file = os.path.join(output_dir, f"{log_key}_iter_{iter_num:07d}.log")
            if os.path.exists(log_file):
                from log_parser import parse_eval_log
                results = parse_eval_log(log_file)
                if log_key == "arc_easy":
                    # arc_easy log contains both arc_easy and arc_challenge
                    for sub in ("arc_easy", "arc_challenge"):
                        if sub in results:
                            r = results[sub]
                            scores_str += f"  {sub}: acc={r['acc']*100:.1f}% acc_norm={r.get('acc_norm',0)*100:.1f}%"
                elif "total" in results:
                    r = results["total"]
                    if "bpb" in r:
                        scores_str += f"  BPB={r['bpb']:.4f} PPL={r.get('ppl', 0):.2f}"
                    else:
                        scores_str += f"  acc={r['acc']*100:.1f}% acc_norm={r.get('acc_norm',0)*100:.1f}%"

            with progress_lock:
                completed[0] += 1
                if success:
                    print(f"  [{completed[0]}/{total}] DONE {name}/{benchmark} ({tokens_B:.2f}B tokens){scores_str}")
                else:
                    failed[0] += 1
                    print(f"  [{completed[0]}/{total}] FAIL {name}/{benchmark} ({tokens_B:.2f}B tokens)")

            task_queue.task_done()

    # Run workers in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_npus) as executor:
        futures = [executor.submit(worker, i) for i in range(num_npus)]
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
