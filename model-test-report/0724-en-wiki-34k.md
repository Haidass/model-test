# 0724-en-wiki-34k

## 训练配置

### 主配置: `20260721_qwen3-143M_GEN-en_20B-wsd-continue.yaml`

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
| save_interval | 1000 |
| training_mode | resume |
| ckpt_load_dir | /mnt/models/0724-load-iter34k |
| data_split | 100,0,0 |

**数据配比:**

| weight | data_dir |
|--------|----------|
| 0.9 | GEN/ultrafineweb-en |
| 0.05 | GEN/wikihow_qa |
| 0.05 | GEN/cosmopedia-wikihow-L1 |

## Checkpoint信息

- 最新iter: 38146
- checkpoint数: 5

## 评测结果

| task | 35000(18.4B) | 36000(18.9B) | 37000(19.4B) | 38000(19.9B) | 38146(20.0B) |
|------|------|------|------|------|------|
| arc_average | 0.4123 | 0.4169 | 0.4166 | 0.4256 | 0.4225 |
| arc_challenge | 0.2449 | 0.2466 | 0.2474 | 0.2585 | 0.2568 |
| arc_easy | 0.4949 | 0.5008 | 0.5000 | 0.5080 | 0.5042 |
| average | 0.4345 | 0.4375 | 0.4399 | 0.4448 | 0.4426 |
| hellaswag | 0.3430 | 0.3438 | 0.3512 | 0.3485 | 0.3494 |
| piqa | 0.6551 | 0.6589 | 0.6610 | 0.6643 | 0.6600 |

### 起点vs终点

| task | first(iter 35000) | final(iter 38146) | Δ |
|------|------|------|---|
| arc_average | 0.4123 | 0.4225 | +1.01% |
| arc_challenge | 0.2449 | 0.2568 | +1.19% |
| arc_easy | 0.4949 | 0.5042 | +0.93% |
| average | 0.4345 | 0.4426 | +0.81% |
| hellaswag | 0.3430 | 0.3494 | +0.65% |
| piqa | 0.6551 | 0.6600 | +0.49% |
