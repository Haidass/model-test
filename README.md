# model-test

NPU 模型评估工具：在 Ascend NPU 上对 MindSpeed-LLM 训练的 checkpoint 做 benchmark 评估（ARC、HellaSwag、PIQA 等），支持多卡并行评测、自动跳过已有结果、自适应纵坐标绘图。

## 目录结构

```
model-test/
├── run.py            # 主入口：python3 run.py <config.yaml> [options]
├── config.py         # 路径、模型预设、Docker 环境、配置校验
├── eval_runner.py    # 并行评测核心：checkpoint 发现、NPU 分配、子进程调度
├── log_parser.py     # 日志解析：ANSI 清理、acc/acc_norm 提取、分数表打印
├── plot_results.py   # 绘图：自适应纵坐标、子图 + 合并图、JSON 导出
├── configs/          # YAML 配置文件
│   ├── example.yaml       # 模板（带详细注释）
│   ├── 0721-multi.yaml    # 0721-multi 模型配置
│   ├── 0721-qa.yaml       # 0721-qa 模型配置
│   ├── 0721.yaml          # 0721 模型配置
│   └── compare_all.yaml   # 多模型对比配置
└── README.md
```

## 快速开始

### 1. 评测 + 绘图（一步到位）

```bash
cd /mnt/models/CODE/model-test
python3 run.py configs/0721-multi.yaml
```

这会：
1. 发现 `/mnt/models/0721-multi` 下的所有 checkpoint（step=null = 全部）
2. 用 8 张 NPU 并行评测 ARC-Easy/Challenge、HellaSwag、PIQA
3. 解析日志、绘制曲线图（自适应纵坐标）、导出 JSON
4. 结果保存到 `/mnt/models/0721-multi/eval_results/`

### 2. 只看分数（不重新评测）

```bash
python3 run.py configs/0721-multi.yaml --scores
```

### 3. 只画图（用已有日志）

```bash
python3 run.py configs/0721-multi.yaml --plot-only
```

### 4. 查看可用 checkpoint

```bash
python3 run.py configs/0721-multi.yaml --list-checkpoints
```

### 5. 只评测不画图

```bash
python3 run.py configs/0721-multi.yaml --eval-only
```

## 配置说明

YAML 配置文件分三个部分：`model`、`benchmarks`、`runtime`、`plot`。

### model

| 字段 | 说明 |
|------|------|
| `name` | 模型名（用于日志目录命名），默认取 checkpoint_dir 的 basename |
| `checkpoint_dir` | 包含 iter_XXXXXXX 子目录的路径 |
| `preset` | 模型架构预设（`qwen3-143M`、`qwen3-400M`），在 config.py MODEL_PRESETS 中定义 |
| `output_dir` | 结果输出目录，`null` = checkpoint_dir/eval_results |
| `overrides` | 可选，覆盖预设中的模型参数 |

### benchmarks

支持的 benchmark：
- `arc_easy` — ARC-Easy（同时评测 ARC-Challenge）
- `arc_challenge` — 同 arc_easy（别名）
- `hellaswag` — HellaSwag
- `piqa` — PIQA
- `openbookqa` — OpenBookQA
- `winogrande` — Winogrande
- `mmlu` — MMLU（57 个科目）

### runtime

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `num_npus` | 8 | 并行 NPU 数量 |
| `npu_start` | 0 | 起始 NPU 编号 |
| `step` | null | checkpoint 间隔过滤，null=全部 |
| `eval_batch_size` | 16 | 评测 batch size |
| `skip_existing` | true | 跳过已有结果的 checkpoint |
| `tokens_per_iter` | 524288 | 每次迭代的 token 数（GBS×seq_len） |
| `num_fewshot` | 0 | few-shot 数量 |
| `master_port_base` | 7000 | torchrun 基础端口 |

### plot

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `metrics` | [acc] | 绘制指标（acc, acc_norm） |
| `y_min` | auto | Y 轴下限，auto=自适应 |
| `y_max` | auto | Y 轴上限，auto=自适应 |
| `y_padding` | 3.0 | 自适应时的上下边距（百分点） |
| `dpi` | 150 | 图像 DPI |
| `separate_subplots` | true | 生成每任务子图 |
| `single_all_in_one` | true | 生成合并总图 |

## 自适应纵坐标

旧脚本硬编码 `set_ylim(15, 75)`，导致 ARC-Challenge（~23%）和 PIQA（~64%）挤在同一范围里，细节看不出来。

新逻辑：
1. 每个子图独立计算数据范围 [min, max]
2. 上下各加 padding（默认 3 个百分点）
3. 不低于 0，不高于 100
4. 最小范围 10% 防止过于压缩

例如 PIQA 数据在 59-65% 之间，Y 轴自动设为 56-68%，细节清晰可见。

## 运行环境

代码运行在宿主机上，通过 `docker exec` 在 `verl` 容器中执行评测。

Docker 容器内环境：
- 容器名：`verl`
- conda 环境：`ms`
- MindSpeed-LLM 路径：`/mnt/models/CODE/MindSpeed-LLM-v2.3.0`
- 评测脚本：`evaluation.py`
- 日志格式：`<task>_iter_<NNNNNNN>.log`

## 添加新模型架构

在 `config.py` 的 `MODEL_PRESETS` 中添加：

```python
"my-model": {
    "num_layers": 24,
    "hidden_size": 1024,
    "num_attention_heads": 16,
    "num_query_groups": 4,
    "ffn_hidden_size": 2816,
    "padded_vocab_size": 64000,
    "seq_length": 4096,
    "max_position_embeddings": 4096,
    "kv_channels": 64,
    "rotary_base": 1000000,
    "tokenizer_path": "/path/to/tokenizer",
},
```

然后在 config YAML 中设 `preset: "my-model"` 即可。

## 多模型对比

分别评测各模型后，用 Python 直接调用 plot 模块做对比：

```python
from plot_results import run_plot_from_logs
from log_parser import scan_all_logs

models = ["0721-multi", "0721-qa", "0721"]
model_data = {}
for m in models:
    model_data[m] = scan_all_logs(m, "/mnt/models/0721-multi/eval_results", 524288)

run_plot_from_logs(
    model_names=models,
    log_dir="/mnt/models/0721-multi/eval_results",
    output_dir="/mnt/models/eval_comparison",
    tokens_per_iter=524288,
)
```

## 与 lighteval v0.9.2 的对齐

本评估对齐 lighteval v0.9.2（非 v0.13.1）：

- **整句编码（whole-text tokenization）**：context 和 continuation 一起编码再切割，而非分别编码
- **acc_norm_nospace**：ARC/HellaSwag/PIQA/OpenBookQA 使用 `ignore_first_space=True` 的字符长度归一化
- **所有任务用 loglikelihood**：非 v0.13 的 generative exact_match
- **完整文本选项**：choice 是完整答案文本，不是 A/B/C/D 字母
