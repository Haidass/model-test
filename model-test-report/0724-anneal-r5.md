# 0724-anneal-r5

## 训练配置

### 主配置: `20260730_anneal_r5_0724_iter685k.yaml`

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
| 0.55 | GEN/ultrafineweb-en-T0 |
| 0.25 | GEN/dclm-edu |
| 0.03 | GEN/cci4-wiki-L1 |
| 0.06 | GEN/wiki_how_all |
| 0.02 | GEN/minimind-pretrain-t2t |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.02 | GEN/rewritten-v1-ebook-20260711 |
| 0.001 | GEN/benchmark_train |

### 配置2: `20260730_qwen3-143M_ultrafineweb-en-T0_cci4-wiki-L_723147it.yaml`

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
| 0.55 | GEN/ultrafineweb-en-T0 |
| 0.25 | GEN/cci4-wiki-L1 |
| 0.05 | GEN/K12_math |
| 0.03 | GEN/wiki_how_all |
| 0.06 | GEN/minimind-pretrain-t2t |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.02 | GEN/rewritten-v1-ebook-20260711 |
| 0.02 | GEN/benchmark_train |

### 配置3: `20260730_qwen3-143M_ultrafineweb-en-T0_dclm-edu_723147it.yaml`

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
| 0.25 | GEN/ultrafineweb-en-T0 |
| 0.30 | GEN/dclm-edu |
| 0.25 | GEN/cci4-wiki-L1 |
| 0.03 | GEN/wiki_how_all |
| 0.06 | GEN/minimind-pretrain-t2t |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.02 | GEN/rewritten-v1-ebook-20260711 |
| 0.02 | GEN/benchmark_train |

### 配置4: `20260730_qwen3-143M_ultrax-ultrafineweb-en_cci4-wi_723147it.yaml`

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
| 0.57 | GEN/ultrax-ultrafineweb-en |
| 0.25 | GEN/cci4-wiki-L1 |
| 0.05 | GEN/K12_math |
| 0.03 | GEN/wiki_how_all |
| 0.06 | GEN/minimind-pretrain-t2t |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.02 | GEN/rewritten-v1-ebook-20260711 |

## Checkpoint信息

- 最新iter: 704000
- checkpoint数: 10

## 评测结果

| task | 686000(359.7B) | 688000(360.7B) | 690000(361.8B) | 692000(362.8B) | 694000(363.9B) | 696000(364.9B) | 698000(366.0B) | 700000(367.0B) | 702000(368.1B) |
|------|------|------|------|------|------|------|------|------|------|
| arc_challenge | 0.2594 | 0.2551 | 0.2628 | 0.2662 | 0.2730 | 0.2696 | 0.2722 | 0.2696 | 0.2619 |
| arc_easy | 0.5198 | 0.5349 | 0.5295 | 0.5202 | 0.5210 | 0.5337 | 0.5143 | 0.5168 | 0.5181 |
| arithmark | 0.3320 | 0.3620 | 0.3780 | 0.3810 | 0.3900 | 0.4240 | 0.3950 | 0.4210 | 0.4400 |
| average | 0.4489 | 0.4548 | 0.4557 | 0.4537 | 0.4569 | 0.4575 | 0.4545 | 0.4563 | 0.4535 |
| hellaswag | 0.3640 | 0.3678 | 0.3715 | 0.3728 | 0.3703 | 0.3690 | 0.3738 | 0.3754 | 0.3736 |
| piqa | 0.6523 | 0.6616 | 0.6589 | 0.6556 | 0.6632 | 0.6578 | 0.6578 | 0.6632 | 0.6605 |

### 起点vs终点

| task | first(iter 686000) | final(iter 702000) | Δ |
|------|------|------|---|
| arc_challenge | 0.2594 | 0.2619 | +0.26% |
| arc_easy | 0.5198 | 0.5181 | -0.17% |
| arithmark | 0.3320 | 0.4400 | +10.80% |
| average | 0.4489 | 0.4535 | +0.47% |
| hellaswag | 0.3640 | 0.3736 | +0.97% |
| piqa | 0.6523 | 0.6605 | +0.82% |
