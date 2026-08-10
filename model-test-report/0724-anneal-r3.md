# 0724-anneal-r3

## 训练配置

配置: `20260729_anneal_r3_0724_iter685k.yaml`

| 参数 | 值 |
|------|-----|
| train_iters | 723147 |
| target_tokens | 379.1B |
| lr | 3e-4 |
| min_lr | 3e-5 |
| lr_decay_style | WSD |
| lr_warmup_iters | 76294 |
| wsd_decay_iters | 38147 |
| gbs | 128 |
| mbs | 2 |
| seq_length | 4096 |
| save_interval | 2000 |
| training_mode | resume |
| ckpt_load_dir | 0724-anneal-load-iter685k |
| adam_beta2 | None |

实验描述: Annealing R3: NO benchmarks_data, n-gram guided mix

**数据配比:**

| weight | data_dir |
|--------|----------|
| 0.32 | GEN/ultrafineweb-en-l3 |
| 0.15 | GEN/ultrafineweb-en-l3-qa |
| 0.12 | GEN/cci4-wiki-L1 |
| 0.05 | GEN/wiki_how_all |
| 0.08 | GEN/math_all |
| 0.09 | GEN/cosmopedia-web-samples-v1 |
| 0.05 | GEN/cosmopedia-stanford-L1 |
| 0.05 | GEN/cci4-stack |
| 0.06 | GEN/rewritten-v1-20260706 |
| 0.03 | GEN/minimind-pretrain-t2t |

## Checkpoint信息

- 评测点数: 5
- 最新评测iter: 694000
- 最新tokens: 363.9B

## 评测结果

| task | 686000(360B) | 688000(361B) | 690000(362B) | 692000(363B) | 694000(364B) |
|------|------|------|------|------|------|
| avg | 0.4382 | 0.4382 | 0.4344 | - | - |
| arc_e | 0.5463 | 0.5417 | 0.5417 | 0.5480 | 0.5404 |
| arc_c | 0.2321 | 0.2406 | 0.2227 | 0.2253 | 0.2381 |
| hella | 0.3125 | 0.3156 | 0.3154 | - | - |
| piqa | 0.6621 | 0.6551 | 0.6578 | 0.6534 | 0.6736 |
| blimp | 0.7709 | 0.7698 | 0.7660 | - | - |
| arith | 0.3530 | 0.3630 | 0.3720 | - | - |
| wiki2 | 32.84 | 32.41 | 32.19 | - | - |

### 起点vs终点

| task | first(iter 686000) | final(iter 694000) | Δ |
|------|------|------|---|
| avg | 0.4382 | - | - |
| arc_e | 0.5463 | 0.5404 | -0.0059 |
| arc_c | 0.2321 | 0.2381 | +0.0060 |
| hella | 0.3125 | - | - |
| piqa | 0.6621 | 0.6736 | +0.0114 |
| blimp | 0.7709 | - | - |
| arith | 0.3530 | - | - |
| wiki2 | 32.84 | - | - |

### 各指标历史最高分

| task | best | iter |
|------|------|------|
| avg | 0.4382 | 686000 |
| arc_e | 0.5480 | 692000 |
| arc_c | 0.2406 | 688000 |
| hella | 0.3156 | 688000 |
| piqa | 0.6736 | 694000 |
| blimp | 0.7709 | 686000 |
| arith | 0.3720 | 690000 |
| wiki2 | 32.19 | 690000 |
