# 0801-cosmo-main

## 训练配置

### 主配置: `20260801_qwen3-143M_GEN-cosmo_20B-wsd.yaml`

| 参数 | 值 |
|------|-----|
| train_iters | 38146 |
| target_tokens | 20.0B |
| lr | 3e-4 |
| min_lr | 3e-5 |
| lr_decay_style | WSD |
| lr_warmup_iters | 3814 |
| gbs | 128 |
| mbs | 2 |
| seq_length | 4096 |
| save_interval | 5000 |
| training_mode | fresh |
| ckpt_load_dir | /mnt/models/0801-cosmo-main |
| data_split | 100,0,0 |

**数据配比:**

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/pretrain_20B-main |

### 配置2: `20260801_qwen3-143M_pretrain_20B_20B.yaml`

| 参数 | 值 |
|------|-----|
| train_iters | 38146 |
| target_tokens | 20.0B |
| lr | 3e-4 |
| min_lr | 3e-5 |
| lr_decay_style | WSD |
| lr_warmup_iters | 500 |
| gbs | 128 |
| mbs | 2 |
| seq_length | 4096 |
| save_interval | 5000 |
| training_mode | fresh |
| ckpt_load_dir | /mnt/models/0801-cosmo-main |
| data_split | 100,0,0 |

**数据配比:**

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/pretrain_20B |

## Checkpoint信息

- 最新iter: 38146
- checkpoint数: 8

## 评测结果

| task | 5000(2.6B) | 10000(5.2B) | 15000(7.9B) | 20000(10.5B) | 25000(13.1B) | 30000(15.7B) | 35000(18.4B) | 38146(20.0B) |
|------|------|------|------|------|------|------|------|------|
| arc_challenge | 0.2500 | 0.2440 | 0.2474 | 0.2602 | 0.2483 | 0.2491 | 0.2526 | 0.2509 |
| arc_easy | 0.4318 | 0.4449 | 0.4760 | 0.4731 | 0.4949 | 0.4861 | 0.4865 | 0.4979 |
| arithmark | 0.3590 | 0.3620 | 0.3550 | 0.3310 | 0.3620 | 0.3430 | 0.3300 | 0.3250 |
| average | 0.3938 | 0.4046 | 0.4181 | 0.4281 | 0.4306 | 0.4276 | 0.4326 | 0.4372 |
| blimp | 0.7113 | 0.7209 | 0.7197 | 0.7176 | 0.7195 | 0.7287 | 0.7169 | 0.7264 |
| hellaswag | 0.2916 | 0.3111 | 0.3213 | 0.3288 | 0.3329 | 0.3364 | 0.3405 | 0.3462 |
| piqa | 0.6017 | 0.6186 | 0.6279 | 0.6502 | 0.6464 | 0.6387 | 0.6507 | 0.6540 |
| wikitext2 | 39.22 | 34.64 | 32.46 | 31.53 | 30.66 | 30.26 | 28.87 | 27.53 |

### 起点vs终点

| task | first(iter 5000) | final(iter 38146) | Δ |
|------|------|------|---|
| arc_challenge | 0.2500 | 0.2509 | +0.09% |
| arc_easy | 0.4318 | 0.4979 | +6.61% |
| arithmark | 0.3590 | 0.3250 | -3.40% |
| average | 0.3938 | 0.4372 | +4.35% |
| blimp | 0.7113 | 0.7264 | +1.51% |
| hellaswag | 0.2916 | 0.3462 | +5.47% |
| piqa | 0.6017 | 0.6540 | +5.22% |
| wikitext2 | 1.32 | 1.19 | -0.13 |
