# 0724-anneal-r7

## 训练配置

配置: `20260803_anneal_r7_0724_iter685k.yaml`

| 参数 | 值 |
|------|-----|
| train_iters | 761294 |
| target_tokens | 399.1B |
| lr | 3e-4 |
| min_lr | 3e-5 |
| lr_decay_style | WSD |
| lr_warmup_iters | 76294 |
| wsd_decay_iters | 76294 |
| gbs | 128 |
| mbs | 2 |
| seq_length | 4096 |
| save_interval | 5000 |
| training_mode | resume |
| ckpt_load_dir | 0724-anneal-load-iter685k |
| adam_beta2 | None |

实验描述: Annealing R7: 40B, T0+wiki+pg19+math+zh-l3, Chinese 20%, all ≤2 epochs

**数据配比:**

| weight | data_dir |
|--------|----------|
| 0.5149 | GEN/ultrafineweb-en-T0 |
| 0.1239 | GEN/wiki_2026 |
| 0.0743 | GEN/pg19 |
| 0.0669 | GEN/math_all/cosmopedia-auto-math-text-L1 |
| 0.0164 | GEN/wiki_how_all |
| 0.0044 | GEN/babylm-100M |
| 0.002 | GEN/benchmark_train |
| 0.000273 | GEN/swag |
| 9.9e-05 | GEN/socialiqa |
| 0.0743 | GEN/ultrafineweb-zh |
| 0.0867 | GEN/minimind-pretrain-t2t |
| 0.0297 | GEN/rewritten-v1-20260706 |
| 0.0052 | GEN/rewritten-v1-ebook-20260711 |

## Checkpoint信息

- 评测点数: 5
- 最新评测iter: 710000
- 最新tokens: 372.2B

## 评测结果

| task | 690000(362B) | 695000(364B) | 700000(367B) | 705000(370B) | 710000(372B) |
|------|------|------|------|------|------|
| avg | 0.4403 | 0.4369 | 0.4383 | 0.4371 | 0.4411 |
| arc_e | 0.5543 | 0.5551 | 0.5581 | 0.5455 | 0.5501 |
| arc_c | 0.2278 | 0.2227 | 0.2312 | 0.2278 | 0.2423 |
| hella | 0.3125 | 0.3149 | 0.3136 | 0.3179 | 0.3163 |
| piqa | 0.6665 | 0.6551 | 0.6502 | 0.6572 | 0.6556 |
| blimp | 0.7793 | 0.7767 | 0.7713 | 0.7731 | 0.7782 |
| arith | 0.3600 | 0.3560 | 0.3790 | 0.3870 | 0.3480 |
| wiki2 | 29.91 | 29.58 | 28.68 | 28.77 | 28.60 |

### 起点vs终点

| task | first(iter 690000) | final(iter 710000) | Δ |
|------|------|------|---|
| avg | 0.4403 | 0.4411 | +0.0008 |
| arc_e | 0.5543 | 0.5501 | -0.0042 |
| arc_c | 0.2278 | 0.2423 | +0.0145 |
| hella | 0.3125 | 0.3163 | +0.0038 |
| piqa | 0.6665 | 0.6556 | -0.0109 |
| blimp | 0.7793 | 0.7782 | -0.0011 |
| arith | 0.3600 | 0.3480 | -0.0120 |
| wiki2 | 29.91 | 28.60 | -1.31 |

### 各指标历史最高分

| task | best | iter |
|------|------|------|
| avg | 0.4411 | 710000 |
| arc_e | 0.5581 | 700000 |
| arc_c | 0.2423 | 710000 |
| hella | 0.3179 | 705000 |
| piqa | 0.6665 | 690000 |
| blimp | 0.7793 | 690000 |
| arith | 0.3870 | 705000 |
| wiki2 | 28.60 | 710000 |
