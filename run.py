#!/usr/bin/env python3
"""
model-test — NPU Benchmark Evaluation Orchestrator
===================================================
Evaluate model checkpoints across multiple benchmarks (ARC, HellaSwag, PIQA, etc.)
on Ascend NPU, parallelized across multiple NPUs. Plot score curves with auto-zoom.

Usage:
    # Single model: eval + plot
    python3 run.py configs/0721-multi.yaml

    # Single model: plot only (skip eval)
    python3 run.py configs/0721-multi.yaml --plot-only

    # Multi-model comparison: eval all + comparison plots
    python3 run.py configs/compare_all.yaml

    # Multi-model: comparison plots only (skip eval)
    python3 run.py configs/compare_all.yaml --plot-only

    # List checkpoints
    python3 run.py configs/0721-multi.yaml --list-checkpoints

    # Print scores
    python3 run.py configs/0721-multi.yaml --scores

Config files live in configs/. See configs/example.yaml for single-model template,
configs/compare_all.yaml for multi-model comparison template.
"""

import os
import sys
import argparse
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from config import (
    validate_config,
    resolve_output_dir,
    CONFIGS_DIR,
    DEFAULTS,
)
from log_parser import scan_all_logs, format_scores_table


def load_config(yaml_path):
    """Load and validate a YAML config file."""
    import yaml
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    return validate_config(cfg)


def is_multi_model(cfg):
    """Check if config is in multi-model mode."""
    return "models" in cfg


def cmd_list_checkpoints(cfg):
    """List all available checkpoints for the model."""
    from eval_runner import discover_checkpoints

    if is_multi_model(cfg):
        # Multi-model: list for each model
        for m in cfg["models"]:
            model_name = m.get("name", os.path.basename(m["checkpoint_dir"]))
            ckpt_dir = m["checkpoint_dir"]
            step = cfg["runtime"]["step"]
            min_iter = cfg["runtime"].get("min_iter")
            tokens_per_iter = cfg["runtime"]["tokens_per_iter"]

            checkpoints = discover_checkpoints(
                ckpt_dir, step, None, cfg["benchmarks"], skip_existing=False, min_iter=min_iter
            )
            print(f"\nModel: {model_name}")
            print(f"  Dir: {ckpt_dir}")
            print(f"  Step: {'all' if step is None else f'every {step} iters'}")
            print(f"  Checkpoints: {len(checkpoints)}")
            for name, iter_num, path in checkpoints:
                tokens_B = iter_num * tokens_per_iter / 1e9
                print(f"    {iter_num:>8}  {tokens_B:>8.2f}B  {name}")
        return

    model = cfg["model"]
    rt = cfg["runtime"]
    ckpt_dir = model["checkpoint_dir"]
    step = rt["step"]
    min_iter = rt.get("min_iter")

    checkpoints = discover_checkpoints(
        ckpt_dir, step, None, cfg["benchmarks"], skip_existing=False, min_iter=min_iter
    )

    tokens_per_iter = rt["tokens_per_iter"]

    print(f"Model: {model.get('name', os.path.basename(ckpt_dir))}")
    print(f"Checkpoint dir: {ckpt_dir}")
    print(f"Step filter: {'all' if step is None else f'every {step} iters'}")
    print(f"Total checkpoints: {len(checkpoints)}")
    print()
    print(f"{'Iter':>8}  {'Tokens(B)':>10}  {'Path'}")
    print("-" * 60)
    for name, iter_num, path in checkpoints:
        tokens_B = iter_num * tokens_per_iter / 1e9
        print(f"{iter_num:>8}  {tokens_B:>10.2f}  {path}")


def cmd_eval(cfg, model_name, model_cfg=None):
    """Run parallel evaluation for one model."""
    from eval_runner import run_parallel_eval

    # For multi-model mode, build a single-model cfg
    if model_cfg is not None:
        single_cfg = {
            "model": model_cfg,
            "benchmarks": cfg["benchmarks"],
            "runtime": cfg["runtime"],
            "plot": cfg.get("plot", {}),
        }
        output_dir = resolve_output_dir(single_cfg)
    else:
        output_dir = resolve_output_dir(cfg)

    return run_parallel_eval(
        single_cfg if model_cfg else cfg, output_dir, model_name
    )


def cmd_plot(cfg, model_name, model_cfg=None):
    """Parse logs and generate plots. Runs inside Docker container."""
    if model_cfg is not None:
        single_cfg = {
            "model": model_cfg,
            "benchmarks": cfg["benchmarks"],
            "runtime": cfg["runtime"],
            "plot": cfg.get("plot", {}),
        }
        output_dir = resolve_output_dir(single_cfg)
    else:
        output_dir = resolve_output_dir(cfg)

    rt = cfg["runtime"]
    plot_cfg = cfg["plot"]
    benchmarks = cfg["benchmarks"]
    metrics = plot_cfg.get("metrics", ["acc"])
    tokens_per_iter = rt["tokens_per_iter"]

    # Determine tasks to plot from benchmarks
    tasks = []
    for b in benchmarks:
        if b == "arc_easy":
            tasks.extend(["arc_easy", "arc_challenge", "arc_average"])
        elif b == "arc_challenge":
            if "arc_easy" not in tasks:
                tasks.extend(["arc_easy", "arc_challenge", "arc_average"])
        else:
            tasks.append(b)
    seen = set()
    tasks = [t for t in tasks if not (t in seen or seen.add(t))]
    if "arc_easy" in tasks and "arc_challenge" in tasks and "arc_average" not in tasks:
        tasks.append("arc_average")
    tasks.append("average")

    tasks_str = repr(tasks)
    metrics_str = repr(metrics)
    plot_cfg_str = repr(plot_cfg)

    script = f'''#!/usr/bin/env python3
import sys, os
sys.path.insert(0, "/mnt/models/CODE/model-test")
os.chdir("/mnt/models/CODE/model-test")

from plot_results import run_plot
from log_parser import scan_all_logs

model_name = {repr(model_name)}
log_dir = {repr(output_dir)}
output_dir = {repr(output_dir)}
tokens_per_iter = {tokens_per_iter}
tasks = {tasks_str}
metrics = {metrics_str}
plot_cfg = {plot_cfg_str}

model_data = {{}}
for model in [model_name]:
    data = scan_all_logs(model, log_dir, tokens_per_iter)
    model_data[model] = data
    if data:
        print(f"  {{model}}: {{len(data)}} checkpoints with results")
    else:
        print(f"  {{model}}: no results found")

if not any(model_data.values()):
    print("Error: no eval results found in", log_dir)
    sys.exit(1)

run_plot(model_data, output_dir, tasks, metrics, plot_cfg)
'''

    script_path = "/tmp/model_test_plot.py"
    with open(script_path, 'w') as f:
        f.write(script)

    import subprocess
    docker_cmd = (
        f"docker exec verl bash -c "
        f"'source /root/miniconda3/etc/profile.d/conda.sh && conda activate ms && "
        f"python3 {script_path}'"
    )
    result = subprocess.run(docker_cmd, shell=True, capture_output=True, text=True, timeout=600)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result.returncode == 0


def cmd_compare(cfg):
    """Generate multi-model comparison plots. Runs inside Docker container."""
    rt = cfg["runtime"]
    plot_cfg = cfg["plot"]
    benchmarks = cfg["benchmarks"]
    metrics = plot_cfg.get("metrics", ["acc"])
    tokens_per_iter = rt["tokens_per_iter"]
    comparison_dir = rt.get("comparison_output_dir",
                            DEFAULTS["comparison_output_dir"])

    # Build tasks list
    tasks = []
    for b in benchmarks:
        if b == "arc_easy":
            tasks.extend(["arc_easy", "arc_challenge", "arc_average"])
        elif b == "arc_challenge":
            if "arc_easy" not in tasks:
                tasks.extend(["arc_easy", "arc_challenge", "arc_average"])
        else:
            tasks.append(b)
    seen = set()
    tasks = [t for t in tasks if not (t in seen or seen.add(t))]
    if "arc_easy" in tasks and "arc_challenge" in tasks and "arc_average" not in tasks:
        tasks.append("arc_average")
    tasks.append("average")

    # Build model specs: [(name, log_dir), ...]
    model_specs = []
    for m in cfg["models"]:
        name = m.get("name", os.path.basename(m["checkpoint_dir"]))
        out = m.get("output_dir") or os.path.join(m["checkpoint_dir"], "eval_results")
        model_specs.append((name, out))

    model_specs_str = repr(model_specs)
    tasks_str = repr(tasks)
    metrics_str = repr(metrics)
    plot_cfg_str = repr(plot_cfg)

    script = f'''#!/usr/bin/env python3
import sys, os
sys.path.insert(0, "/mnt/models/CODE/model-test")
os.chdir("/mnt/models/CODE/model-test")

from plot_results import run_comparison

model_specs = {model_specs_str}
output_dir = {repr(comparison_dir)}
tasks = {tasks_str}
metrics = {metrics_str}
plot_cfg = {plot_cfg_str}
tokens_per_iter = {tokens_per_iter}

print("=== Multi-Model Comparison ===")
print()

run_comparison(model_specs, output_dir, tasks, metrics, plot_cfg, tokens_per_iter)
'''

    script_path = "/tmp/model_test_compare.py"
    with open(script_path, 'w') as f:
        f.write(script)

    import subprocess
    docker_cmd = (
        f"docker exec verl bash -c "
        f"'source /root/miniconda3/etc/profile.d/conda.sh && conda activate ms && "
        f"python3 {script_path}'"
    )
    result = subprocess.run(docker_cmd, shell=True, capture_output=True, text=True, timeout=600)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result.returncode == 0


def cmd_print_scores(cfg, model_name, model_cfg=None):
    """Print the scores table from existing logs."""
    if model_cfg is not None:
        single_cfg = {
            "model": model_cfg,
            "benchmarks": cfg["benchmarks"],
            "runtime": cfg["runtime"],
            "plot": cfg.get("plot", {}),
        }
        output_dir = resolve_output_dir(single_cfg)
    else:
        output_dir = resolve_output_dir(cfg)

    rt = cfg["runtime"]
    tokens_per_iter = rt["tokens_per_iter"]

    data = scan_all_logs(model_name, output_dir, tokens_per_iter)
    if not data:
        print(f"No results found in {output_dir}")
        return False

    print()
    print(format_scores_table(data))
    print()

    latest = data[-1]
    print(f"Latest checkpoint: iter {latest['iter']} ({latest['tokens_B']:.2f}B tokens)")
    for task, scores in sorted(latest["results"].items()):
        if "bpb" in scores:
            print(f"  {task:15s}: BPB={scores['bpb']:.4f}  PPL={scores.get('ppl',0):.2f}  "
                  f"(n_bytes={scores.get('n_samples', scores['n'])})")
        else:
            print(f"  {task:15s}: acc={scores['acc']*100:.2f}%  "
                  f"acc_norm={scores['acc_norm']*100:.2f}%  (n={scores['n']})")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="model-test: NPU benchmark evaluation orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", help="Path to YAML config file")
    parser.add_argument("--eval-only", action="store_true",
                        help="Run evaluation only, skip plotting")
    parser.add_argument("--plot-only", action="store_true",
                        help="Generate plots from existing logs, skip evaluation")
    parser.add_argument("--list-checkpoints", action="store_true",
                        help="List available checkpoints and exit")
    parser.add_argument("--scores", action="store_true",
                        help="Print scores table from existing logs and exit")
    parser.add_argument("--print-config", action="store_true",
                        help="Print the loaded config and exit")

    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.print_config:
        import json
        print(json.dumps(cfg, indent=2, default=str))
        return

    if args.list_checkpoints:
        cmd_list_checkpoints(cfg)
        return

    # ─── Multi-model mode ──────────────────────────────────────
    if is_multi_model(cfg):
        models = cfg["models"]
        n_models = len(models)

        print(f"\n{'='*60}")
        print(f"model-test: Multi-Model Comparison ({n_models} models)")
        for m in models:
            name = m.get("name", os.path.basename(m["checkpoint_dir"]))
            print(f"  - {name}: {m['checkpoint_dir']}")
        print(f"{'='*60}\n")

        if args.scores:
            for m in models:
                name = m.get("name", os.path.basename(m["checkpoint_dir"]))
                print(f"\n--- {name} ---")
                cmd_print_scores(cfg, name, m)
            return

        # Phase 1: Evaluate each model (if not --plot-only)
        if not args.plot_only:
            for m in models:
                name = m.get("name", os.path.basename(m["checkpoint_dir"]))
                print(f"\n{'='*40}")
                print(f"Evaluating: {name}")
                print(f"{'='*40}\n")

                cmd_eval(cfg, name, m)

                if not args.eval_only:
                    cmd_plot(cfg, name, m)

                cmd_print_scores(cfg, name, m)

        # Phase 2: Generate comparison plots
        print(f"\n{'='*40}")
        print(f"Generating comparison plots")
        print(f"{'='*40}\n")

        cmd_compare(cfg)

        comparison_dir = cfg["runtime"].get("comparison_output_dir",
                                             DEFAULTS["comparison_output_dir"])
        print(f"\nComparison plots saved to: {comparison_dir}")
        return

    # ─── Single-model mode (backward compatible) ────────────────
    model_name = cfg["model"].get("name") or os.path.basename(cfg["model"]["checkpoint_dir"])

    if args.scores:
        cmd_print_scores(cfg, model_name)
        return

    if args.plot_only:
        cmd_plot(cfg, model_name)
        return

    print(f"\n{'='*60}")
    print(f"model-test: Evaluating '{model_name}'")
    print(f"{'='*60}\n")

    success = cmd_eval(cfg, model_name)

    if not args.eval_only:
        print("\n--- Generating plots ---\n")
        cmd_plot(cfg, model_name)

    cmd_print_scores(cfg, model_name)


if __name__ == "__main__":
    main()
