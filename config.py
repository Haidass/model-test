#!/usr/bin/env python3
"""
model-test — Configuration Module
==================================
Paths, model presets, Docker environment, and defaults.

This module centralizes all environment-specific constants so the rest
of the project stays declarative and config-driven.
"""

import os

# ============================================================
# Paths
# ============================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MINDSPEED_ROOT = "/mnt/models/CODE/MindSpeed-LLM-v2.3.0"
EVAL_ENTRY = os.path.join(MINDSPEED_ROOT, "evaluation.py")
CONFIGS_DIR = os.path.join(PROJECT_DIR, "configs")

# ============================================================
# Docker / Environment
# ============================================================
DOCKER_CONTAINER = "verl"

# Docker env activation command (runs inside container)
# This is the fixed prefix for all eval commands — users don't need to touch it.
DOCKER_ENV = (
    "source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh && "
    "export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:"
    "/usr/local/Ascend/driver/lib64:$LD_LIBRARY_PATH && "
    "source /root/miniconda3/etc/profile.d/conda.sh && "
    "conda activate ms && "
    "export TORCH_DEVICE_BACKEND_AUTOLOAD=0 && "
    "export HOME=/mnt/models && "
    "export CUDA_DEVICE_MAX_CONNECTIONS=1"
)

# ============================================================
# Benchmark data paths
# ============================================================
BENCHMARK_DATA = {
    "arc_easy":       "/mnt/models/BENCHMARKS/arc/test",
    "arc_challenge":  "/mnt/models/BENCHMARKS/arc/test",
    "hellaswag":      "/mnt/models/BENCHMARKS/hellaswag/test",
    "piqa":           "/mnt/models/BENCHMARKS/piqa/test",
    "openbookqa":     "/mnt/models/BENCHMARKS/openbookqa/test",
    "winogrande":     "/mnt/models/BENCHMARKS/winogrande/test",
    "mmlu":           "/mnt/models/BENCHMARKS/mmlu/data/test",
    "agieval":        "/mnt/models/BENCHMARKS/agieval/test",
    "blimp":          "/mnt/models/BENCHMARKS/blimp/test",
    "arithmark":      "/mnt/models/BENCHMARKS/arithmark/test",
    "wikitext2":      "/mnt/models/BENCHMARKS/wikitext2/test",
    "acibench":       "/mnt/models/BENCHMARKS/ACI-BENCH/test/test-00000-of-00001.parquet",
    "csqa":           "/mnt/models/BENCHMARKS/csqa/test",
    "siqa":           "/mnt/models/BENCHMARKS/siqa/test",
    "sciq":           "/mnt/models/BENCHMARKS/sciq/test",
}


# ============================================================
# Model architecture presets
# ============================================================
# Each preset defines the Megatron/MindSpeed model args.
# Add new architectures here; configs reference them by name.
MODEL_PRESETS = {
    "qwen3-143M": {
        "num_layers": 30,
        "hidden_size": 576,
        "num_attention_heads": 9,
        "num_query_groups": 3,
        "ffn_hidden_size": 1536,
        "padded_vocab_size": 64000,
        "seq_length": 4096,
        "max_position_embeddings": 4096,
        "kv_channels": 64,
        "rotary_base": 100000,
        "tokenizer_path": "/mnt/models/TOKENIZER_GEN/tokenizer_sp_v3_64k",
    },
    "qwen3-400M": {
        "num_layers": 40,
        "hidden_size": 896,
        "num_attention_heads": 14,
        "num_query_groups": 2,
        "ffn_hidden_size": 3024,
        "padded_vocab_size": 64000,
        "seq_length": 4096,
        "max_position_embeddings": 4096,
        "kv_channels": 64,
        "rotary_base": 100000,
        "tokenizer_path": "/mnt/models/TOKENIZER_GEN/tokenizer_sp_v3_64k",
    },
    "qwen3-56M": {
        "num_layers": 20,
        "hidden_size": 384,
        "num_attention_heads": 6,
        "num_query_groups": 2,
        "ffn_hidden_size": 1024,
        "padded_vocab_size": 64000,
        "seq_length": 4096,
        "max_position_embeddings": 4096,
        "kv_channels": 64,
        "rotary_base": 100000,
        "tokenizer_path": "/mnt/models/TOKENIZER_GEN/tokenizer_sp_v3_64k",
    },
    "qwen3-263M": {
        "num_layers": 34,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_query_groups": 4,
        "ffn_hidden_size": 2048,
        "padded_vocab_size": 64000,
        "seq_length": 4096,
        "max_position_embeddings": 4096,
        "kv_channels": 64,
        "rotary_base": 100000,
        "tokenizer_path": "/mnt/models/TOKENIZER_GEN/tokenizer_sp_v3_64k",
    },
    "qwen3-469M": {
        "num_layers": 28,
        "hidden_size": 1152,
        "num_attention_heads": 18,
        "num_query_groups": 6,
        "ffn_hidden_size": 3072,
        "padded_vocab_size": 64000,
        "seq_length": 4096,
        "max_position_embeddings": 4096,
        "kv_channels": 64,
        "rotary_base": 100000,
        "tokenizer_path": "/mnt/models/TOKENIZER_GEN/tokenizer_sp_v3_64k",
    },
    "qwen3-803M": {
        "num_layers": 28,
        "hidden_size": 1536,
        "num_attention_heads": 24,
        "num_query_groups": 8,
        "ffn_hidden_size": 4096,
        "padded_vocab_size": 64000,
        "seq_length": 4096,
        "max_position_embeddings": 4096,
        "kv_channels": 64,
        "rotary_base": 100000,
        "tokenizer_path": "/mnt/models/TOKENIZER_GEN/tokenizer_sp_v3_64k",
    },
}

# ============================================================
# Task → benchmark group mapping
# ============================================================
# arc_easy auto-includes arc_challenge (they share the same data dir).
# The eval script runs both when arc_easy is requested.
TASK_GROUPS = {
    "arc_easy":       ["arc_easy", "arc_challenge"],
    "arc_challenge":  ["arc_easy", "arc_challenge"],  # alias
    "hellaswag":      ["hellaswag"],
    "piqa":           ["piqa"],
    "openbookqa":     ["openbookqa"],
    "winogrande":     ["winogrande"],
    "mmlu":           ["mmlu"],
    "agieval":        ["agieval"],
    "blimp":          ["blimp"],
    "arithmark":      ["arithmark"],
    "wikitext2":      ["wikitext2"],
    "acibench":       ["acibench"],
    "csqa":           ["csqa"],
    "siqa":           ["siqa"],
    "sciq":           ["sciq"],
}

# ============================================================
# Defaults
# ============================================================
DEFAULTS = {
    "benchmarks": ["arc_easy", "hellaswag", "piqa"],
    "num_npus": 8,
    "npu_start": 0,
    "step": None,           # None = all checkpoints
    "min_iter": None,       # None = no minimum; int = only eval checkpoints > min_iter
    "eval_batch_size": 16,
    "skip_existing": True,
    "tokens_per_iter": 524288,  # GBS=128 × seq_len=4096
    "num_fewshot": 0,
    "master_port_base": 6999,
    "comparison_output_dir": "/mnt/models/CODE/model-test/comparison_output",
    "plot": {
        "metrics": ["acc"],
        "y_min": "auto",     # "auto" or float
        "y_max": "auto",     # "auto" or float
        "y_padding": 3.0,    # percentage points of padding when auto
        "dpi": 150,
        "separate_subplots": True,
        "single_all_in_one": True,  # also produce a combined plot
        "annotate": False,   # annotate scores on data points (set True to enable)
    },
}

# ============================================================
# Config validation
# ============================================================
def validate_config(cfg):
    """Validate a loaded YAML config. Raises AssertionError on invalid configs.

    Supports two modes:
    1. Single model: has 'model' section (backward compatible)
    2. Multi-model: has 'models' list (for comparison)
    """
    # Multi-model mode
    if "models" in cfg:
        assert isinstance(cfg["models"], list) and len(cfg["models"]) >= 2, \
            "Config 'models' must be a list of at least 2 model entries"
        for i, m in enumerate(cfg["models"]):
            assert "checkpoint_dir" in m, f"models[{i}] missing checkpoint_dir"
            assert os.path.isdir(m["checkpoint_dir"]), \
                f"models[{i}] checkpoint_dir does not exist: {m['checkpoint_dir']}"
            m.setdefault("name", os.path.basename(m["checkpoint_dir"]))
            assert "preset" in m, f"models[{i}] missing preset"
            assert m["preset"] in MODEL_PRESETS, \
                f"models[{i}] unknown preset '{m['preset']}'"
            m.setdefault("output_dir", None)
    else:
        # Single model mode
        assert "model" in cfg, "Config missing 'model' or 'models' section"
        model = cfg["model"]
        assert "checkpoint_dir" in model, "Config missing model.checkpoint_dir"
        assert os.path.isdir(model["checkpoint_dir"]), \
            f"checkpoint_dir does not exist: {model['checkpoint_dir']}"

        # Model preset
        assert "preset" in model, "Config missing model.preset"
        assert model["preset"] in MODEL_PRESETS, \
            f"Unknown model preset '{model['preset']}'. Available: {list(MODEL_PRESETS.keys())}"

        # Optional overrides
        model.setdefault("output_dir", None)  # None = checkpoint_dir/eval_results

    # Benchmarks
    cfg.setdefault("benchmarks", list(DEFAULTS["benchmarks"]))
    for b in cfg["benchmarks"]:
        assert b in BENCHMARK_DATA, \
            f"Unknown benchmark '{b}'. Available: {list(BENCHMARK_DATA.keys())}"

    # Runtime
    cfg.setdefault("runtime", {})
    rt = cfg["runtime"]
    rt.setdefault("num_npus", DEFAULTS["num_npus"])
    rt.setdefault("npu_start", DEFAULTS["npu_start"])
    rt.setdefault("step", DEFAULTS["step"])
    rt.setdefault("min_iter", DEFAULTS["min_iter"])
    rt.setdefault("eval_batch_size", DEFAULTS["eval_batch_size"])
    rt.setdefault("skip_existing", DEFAULTS["skip_existing"])
    rt.setdefault("tokens_per_iter", DEFAULTS["tokens_per_iter"])
    rt.setdefault("num_fewshot", DEFAULTS["num_fewshot"])
    rt.setdefault("comparison_output_dir", DEFAULTS["comparison_output_dir"])

    # Plot
    cfg.setdefault("plot", {})
    plot = cfg["plot"]
    for k, v in DEFAULTS["plot"].items():
        plot.setdefault(k, v)

    return cfg


def resolve_output_dir(cfg):
    """Determine the output directory for eval results."""
    model = cfg["model"]
    out = model.get("output_dir")
    if out:
        return out
    return os.path.join(model["checkpoint_dir"], "eval_results")


def resolve_model_args(preset_name, overrides=None):
    """Build the Megatron model args list from a preset."""
    preset = MODEL_PRESETS[preset_name].copy()
    if overrides:
        preset.update(overrides)

    args = [
        f"--num-layers {preset['num_layers']}",
        f"--hidden-size {preset['hidden_size']}",
        f"--num-attention-heads {preset['num_attention_heads']}",
        f"--ffn-hidden-size {preset['ffn_hidden_size']}",
        f"--max-position-embeddings {preset['max_position_embeddings']}",
        f"--seq-length {preset['seq_length']}",
        f"--make-vocab-size-divisible-by 1",
        f"--padded-vocab-size {preset['padded_vocab_size']}",
        f"--rotary-base {preset['rotary_base']}",
        f"--micro-batch-size 1",
        f"--disable-bias-linear",
        f"--swiglu",
        f"--tokenizer-type PretrainedFromHF",
        f"--tokenizer-name-or-path {preset['tokenizer_path']}",
        f"--normalization RMSNorm",
        f"--position-embedding-type rope",
        f"--norm-epsilon 1e-6",
        f"--hidden-dropout 0",
        f"--attention-dropout 0",
        f"--no-gradient-accumulation-fusion",
        f"--attention-softmax-in-fp32",
        f"--exit-on-missing-checkpoint",
        f"--no-masked-softmax-fusion",
        f"--group-query-attention",
        f"--num-query-groups {preset['num_query_groups']}",
        f"--seed 42",
        f"--bf16",
        # Spec for Qwen3 architecture
        f"--spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        f"--kv-channels {preset['kv_channels']}",
        f"--qk-layernorm",
        f"--use-rotary-position-embeddings",
    ]
    return " ".join(args)
