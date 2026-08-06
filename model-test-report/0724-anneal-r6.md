# 0724-anneal-r6

## 训练配置

### 主配置: `20260730_anneal_r6_0724_iter685k.yaml`

| 参数 | 值 |
|------|-----|
| train_iters | 723147 |
| lr | 3e-4 |
| min_lr | 3e-5 |
| lr_decay_style | WSD |
| lr_warmup_iters | 76294 |
| gbs | 128 |
| mbs | 2 |
| seq_length | 4096 |
| save_interval | 2000 |
| training_mode | resume |
| ckpt_load_dir | /mnt/models/0724-anneal-load-iter685k |
| data_split | 100,0,0 |

**数据配比:**

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/r6_mix |

### 配置2: `20260730_qwen3-143M_dclm-edu_ultrafineweb-en-T0_723147it.yaml`

| 参数 | 值 |
|------|-----|
| train_iters | 723147 |
| lr | 3e-4 |
| min_lr | 3e-5 |
| lr_decay_style | WSD |
| lr_warmup_iters | 76294 |
| gbs | 128 |
| mbs | 2 |
| seq_length | 4096 |
| save_interval | 2000 |
| training_mode | resume |
| ckpt_load_dir | /mnt/models/0724-anneal-load-iter685k |
| data_split | 100,0,0 |

**数据配比:**

| weight | data_dir |
|--------|----------|
| 0.50 | GEN/dclm-edu |
| 0.15 | GEN/ultrafineweb-en-T0 |
| 0.15 | GEN/cci4-wiki-L1 |
| 0.01 | GEN/benchmark_train |
| 0.03 | GEN/wiki_how_all |
| 0.06 | GEN/minimind-pretrain-t2t |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.02 | GEN/rewritten-v1-ebook-20260711 |
| 0.001 | GEN/blimp_grammar |

### 配置3: `20260730_qwen3-143M_ultrax-ultrafineweb-en_dclm-ed_723147it.yaml`

| 参数 | 值 |
|------|-----|
| train_iters | 723147 |
| lr | 3e-4 |
| min_lr | 3e-5 |
| lr_decay_style | WSD |
| lr_warmup_iters | 76294 |
| gbs | 128 |
| mbs | 2 |
| seq_length | 4096 |
| save_interval | 2000 |
| training_mode | resume |
| ckpt_load_dir | /mnt/models/0724-anneal-load-iter685k |
| data_split | 100,0,0 |

**数据配比:**

| weight | data_dir |
|--------|----------|
| 0.50 | GEN/ultrax-ultrafineweb-en |
| 0.15 | GEN/dclm-edu |
| 0.15 | GEN/cci4-wiki-L1 |
| 0.01 | GEN/benchmark_train |
| 0.03 | GEN/wiki_how_all |
| 0.06 | GEN/minimind-pretrain-t2t |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.02 | GEN/rewritten-v1-ebook-20260711 |
| 0.001 | GEN/blimp_grammar |

## Checkpoint信息

- 最新iter: 723147
- checkpoint数: 20

## 评测结果

| task | 686000(359.7B) | 688000(360.7B) | 696000(364.9B) | 704000(369.1B) | 712000(373.3B) | 720000(377.5B) | 723147(379.1B) |
|------|------|------|------|------|------|------|------|
| arc_challenge | 0.2662 | 0.2671 | 0.2756 | 0.2824 | 0.2713 | 0.2739 | 0.2730 |
| arc_easy | 0.5400 | 0.5244 | 0.5231 | 0.5152 | 0.4941 | 0.5084 | 0.5025 |
| average | 0.4596 | 0.4603 | 0.4638 | 0.4672 | 0.4568 | 0.4625 | 0.4610 |
| blimp | 0.7530 | 0.7533 | 0.7287 | 0.7222 | 0.7260 | 0.7254 | 0.7228 |
| hellaswag | 0.3717 | 0.3858 | 0.3983 | 0.4047 | 0.4052 | 0.4022 | 0.4059 |
| piqa | 0.6605 | 0.6638 | 0.6583 | 0.6665 | 0.6567 | 0.6654 | 0.6627 |
| wikitext2 | 31.34 | 31.49 | 35.26 | 41.30 | 47.07 | 52.38 | 54.23 |

### 起点vs终点

| task | first(iter 686000) | final(iter 723147) | Δ |
|------|------|------|---|
| arc_challenge | 0.2662 | 0.2730 | +0.68% |
| arc_easy | 0.5400 | 0.5025 | -3.75% |
| average | 0.4596 | 0.4610 | +0.14% |
| blimp | 0.7530 | 0.7228 | -3.03% |
| hellaswag | 0.3717 | 0.4059 | +3.42% |
| piqa | 0.6605 | 0.6627 | +0.22% |
| wikitext2 | 1.24 | 1.44 | +0.20 |
