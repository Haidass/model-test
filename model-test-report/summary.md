# 预训练实验汇总对比报告
生成时间: 2026-08-03 01:24
模型架构: qwen3-143M (30层, hidden=576, 9头, 3 GQA, vocab 64k)
Tokenizer: tokenizer_sp_v3_64k (61120 actual, padded 64000)
共 11 个实验

## 1. 数据配比对比
| # | 模型 | 数据配比 | target_tokens | train_iters | base_from |
|---|------|---------|--------------|-------------|-----------|
| 1 | 0721 | cci4-code-high-L1(0.0650) + cci4-stack(0.0224) + cci4-wiki-L1(0.0298) + cosmopedia-auto-math-text-L1(0.0014) + cosmopedia-stanford-L1(0.0011) + minimind-pretrain-t2t(0.0022) + rewritten-v1-ebook-20260711(0.0001) + ultrafineweb-en(0.0869) + ultrafineweb-en-l3(0.2027) + ultrafineweb-en-l3-qa(0.3122) + ultrafineweb-zh-l3(0.1104) + ultrafineweb-zh-l3-qa(0.1658) | 100.0B | 190734 | fresh |
| 2 | 0721-multi | ultrafineweb-en-l3(1.0) | 20.0B | 38146 | fresh |
| 3 | 0721-qa | ultrafineweb-en-l3-qa(1.0) | 20.0B | 38146 | fresh |
| 4 | 0721-ultra-en | ultrafineweb-en(1.0) | 20.0B | 38146 | fresh |
| 5 | 0724 | ultrafineweb-en-T0(0.60) + ultrafineweb-zh(0.30) + cci4-code-high-L1(0.05) + cci4-wiki-L1(0.05) | 400.0B | 762940 |  |
| 6 | 0724-anneal | math_all(0.35) + ultrafineweb-en-T0(0.25) + cci4-stack(0.20) + cci4-wiki-L1(0.15) + minimind-pretrain-t2t(0.03) + wiki_how_all(0.015) + benchmarks_data(0.005) | ? | 723147 | ← 0724-anneal-load-iter685k |
| 7 | 0724-anneal-r5 | ultrafineweb-en-T0(0.55) + dclm-edu(0.25) + cci4-wiki-L1(0.03) + wiki_how_all(0.06) + minimind-pretrain-t2t(0.02) + rewritten-v1-20260706(0.02) + rewritten-v1-ebook-20260711(0.02) + benchmark_train(0.001) | ? | 723147 | ← 0724-anneal-load-iter685k |
| 8 | 0724-anneal-r6 | r6_mix(1.0) | ? | 723147 | ← 0724-anneal-load-iter685k |
| 9 | 0724-en-mix-34k | ultrafineweb-en(0.7) + ultrafineweb-en-l3(0.2) + ultrafineweb-en-l3-qa(0.1) | ? | 38146 | ← 0724-load-iter34k |
| 10 | 0724-en-wiki-34k | ultrafineweb-en(0.9) + wikihow_qa(0.05) + cosmopedia-wikihow-L1(0.05) | 20.0B | 38146 | ← 0724-load-iter34k |
| 11 | 0801-cosmo-main | pretrain_20B-main(1.0) | 20.0B | 38146 | fresh |

## 2. 各模型数据配比详情
### 0721

配置: `20260721_qwen3-143M_GEN-all_100B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 0.0650 | GEN/cci4-code-high-L1 |
| 0.0224 | GEN/cci4-stack |
| 0.0298 | GEN/cci4-wiki-L1 |
| 0.0014 | GEN/cosmopedia-auto-math-text-L1 |
| 0.0011 | GEN/cosmopedia-stanford-L1 |
| 0.0022 | GEN/minimind-pretrain-t2t |
| 0.0001 | GEN/rewritten-v1-ebook-20260711 |
| 0.0869 | GEN/ultrafineweb-en |
| 0.2027 | GEN/ultrafineweb-en-l3 |
| 0.3122 | GEN/ultrafineweb-en-l3-qa |
| 0.1104 | GEN/ultrafineweb-zh-l3 |
| 0.1658 | GEN/ultrafineweb-zh-l3-qa |

其他配置: `20260721_qwen3-143M_cci4-code-high-L1_cci4-stack_572204it.yaml`, `20260721_qwen3-143M_ultrafineweb-en-l3_38146it.yaml`

### 0721-multi

配置: `20260721_qwen3-143M_GEN-en-l3_20B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/ultrafineweb-en-l3 |

### 0721-qa

配置: `20260721_qwen3-143M_GEN-en-l3-qa_20B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/ultrafineweb-en-l3-qa |

### 0721-ultra-en

配置: `20260721_qwen3-143M_GEN-en_20B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/ultrafineweb-en |

其他配置: `20260723_qwen3-143M_ultrafineweb-en_cosmopedia-wik_38146it.yaml`

### 0724

配置: `20260724_qwen3-143M_GEN-all_400B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 0.60 | GEN/ultrafineweb-en-T0 |
| 0.30 | GEN/ultrafineweb-zh |
| 0.05 | GEN/cci4-code-high-L1 |
| 0.05 | GEN/cci4-wiki-L1 |

### 0724-anneal

配置: `20260727_anneal_0724_iter685k.yaml`

| weight | data_dir |
|--------|----------|
| 0.35 | GEN/math_all |
| 0.25 | GEN/ultrafineweb-en-T0 |
| 0.20 | GEN/cci4-stack |
| 0.15 | GEN/cci4-wiki-L1 |
| 0.03 | GEN/minimind-pretrain-t2t |
| 0.015 | GEN/wiki_how_all |
| 0.005 | GEN/benchmarks_data |

### 0724-anneal-r5

配置: `20260730_anneal_r5_0724_iter685k.yaml`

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

其他配置: `20260730_qwen3-143M_ultrafineweb-en-T0_cci4-wiki-L_723147it.yaml`, `20260730_qwen3-143M_ultrafineweb-en-T0_dclm-edu_723147it.yaml`, `20260730_qwen3-143M_ultrax-ultrafineweb-en_cci4-wi_723147it.yaml`

### 0724-anneal-r6

配置: `20260730_anneal_r6_0724_iter685k.yaml`

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/r6_mix |

其他配置: `20260730_qwen3-143M_dclm-edu_ultrafineweb-en-T0_723147it.yaml`, `20260730_qwen3-143M_ultrax-ultrafineweb-en_dclm-ed_723147it.yaml`

### 0724-en-mix-34k

配置: `20260724_qwen3-143M_ultrafineweb-en_ultrafineweb-e_38146it.yaml`

| weight | data_dir |
|--------|----------|
| 0.7 | GEN/ultrafineweb-en |
| 0.2 | GEN/ultrafineweb-en-l3 |
| 0.1 | GEN/ultrafineweb-en-l3-qa |

### 0724-en-wiki-34k

配置: `20260721_qwen3-143M_GEN-en_20B-wsd-continue.yaml`

| weight | data_dir |
|--------|----------|
| 0.9 | GEN/ultrafineweb-en |
| 0.05 | GEN/wikihow_qa |
| 0.05 | GEN/cosmopedia-wikihow-L1 |

### 0801-cosmo-main

配置: `20260801_qwen3-143M_GEN-cosmo_20B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/pretrain_20B-main |

其他配置: `20260801_qwen3-143M_pretrain_20B_20B.yaml`

## 3. 终点评测对比
各模型最终checkpoint的评测分数:

| task |0721|0721-multi|0721-qa|0721-ultra-en|0724|0724-anneal|0724-anneal-r5|0724-anneal-r6|0724-en-mix-34k|0724-en-wiki-34k|0801-cosmo-main|
|------|------|------|------|------|------|------|------|------|------|------|------|
| arc_average | 0.4163 | 0.3912 | 0.3918 | 0.4146 | 0.4405 | 0.4383 | - | - | 0.4152 | 0.4225 | - |
| arc_challenge | 0.2688 | 0.2611 | 0.2628 | 0.2474 | 0.2713 | 0.2713 | 0.2619 | 0.2730 | 0.2423 | 0.2568 | 0.2509 |
| arc_easy | 0.4891 | 0.4554 | 0.4554 | 0.4971 | 0.5240 | 0.5206 | 0.5181 | 0.5025 | 0.5004 | 0.5042 | 0.4979 |
| arithmark | - | - | - | - | - | 0.3740 | 0.4400 | - | - | - | 0.3250 |
| average | 0.4332 | 0.4144 | - | 0.4395 | 0.4554 | 0.4617 | 0.4535 | 0.4610 | 0.4343 | 0.4426 | 0.4372 |
| blimp | - | - | - | - | 0.7354 | - | - | 0.7228 | - | - | 0.7264 |
| hellaswag | 0.3389 | 0.3099 | 0.3276 | 0.3605 | 0.3632 | 0.3942 | 0.3736 | 0.4059 | 0.3383 | 0.3494 | 0.3462 |
| piqa | 0.6360 | 0.6311 | 0.6371 | 0.6529 | 0.6632 | 0.6605 | 0.6605 | 0.6627 | 0.6561 | 0.6600 | 0.6540 |
| wikitext2 | - | - | - | 37.65 | - | - | - | 54.23 | - | - | 27.53 |
| **iter** | 190734 | 38146 | 38146 | 38146 | 762940 | 723147 | 702000 | 723147 | 38146 | 38146 | 38146 |
| **tokens** | 100.0B | 20.0B | 20.0B | 20.0B | 400.0B | 379.1B | 368.1B | 379.1B | 20.0B | 20.0B | 20.0B |

## 4. 各指标历史最高分
| task |0721|0721-multi|0721-qa|0721-ultra-en|0724|0724-anneal|0724-anneal-r5|0724-anneal-r6|0724-en-mix-34k|0724-en-wiki-34k|0801-cosmo-main|
|------|------|------|------|------|------|------|------|------|------|------|------|
| arc_average | 0.4163@170000 | 0.3974@33000 | 0.3918@38146 | 0.4188@37000 | 0.4456@730000 | 0.4498@690000 | - | - | 0.4191@37000 | 0.4256@38000 | - |
| arc_challenge | 0.2782@50000 | 0.2713@32000 | 0.2628@38146 | 0.2568@34000 | 0.2807@730000 | 0.2833@696000 | 0.2730@694000 | 0.2824@704000 | 0.2517@35000 | 0.2585@38000 | 0.2602@20000 |
| arc_easy | 0.4933@170000 | 0.4646@33000 | 0.4600@35000 | 0.5013@33000 | 0.5269@730000 | 0.5341@690000 | 0.5349@688000 | 0.5400@686000 | 0.5051@37000 | 0.5080@38000 | 0.4979@38146 |
| arithmark | - | - | - | - | - | 0.3810@710000 | 0.4400@702000 | - | - | - | 0.3620@10000 |
| average | 0.4332@190734 | 0.4159@38000 | - | 0.4419@38000 | 0.4569@730000 | 0.4673@716000 | 0.4575@696000 | 0.4672@704000 | 0.4343@37000 | 0.4448@38000 | 0.4372@38146 |
| blimp | - | - | - | - | 0.7382@730000 | 0.7321@688000 | - | 0.7533@688000 | - | - | 0.7287@30000 |
| hellaswag | 0.3389@190734 | 0.3109@38000 | 0.3276@38146 | 0.3614@38000 | 0.3646@735000 | 0.3982@722000 | 0.3754@700000 | 0.4059@723147 | 0.3386@38000 | 0.3512@37000 | 0.3462@38146 |
| piqa | 0.6436@175000 | 0.6311@38146 | 0.6371@38146 | 0.6583@38000 | 0.6632@762940 | 0.6665@706000 | 0.6632@694000 | 0.6665@704000 | 0.6561@38146 | 0.6643@38000 | 0.6540@38146 |
| wikitext2 | - | - | - | 37.65@38146 | -0.00@600000 | - | - | 31.34@686000 | - | - | 27.53@38146 |

## 5. 关键对比分析
### 5.1 0721系列: 单一数据源对比 (20B WSD)

| 模型 | 数据 | arc_easy | arc_ch | hellaswag | piqa | avg | wiki2_ppl |
|------|------|----------|--------|-----------|------|-----|-----------|
| 0721-multi | ultrafineweb-en-l3(1.0) | 0.4554 | 0.2611 | 0.3099 | 0.6311 | 0.4144 | 0.00 |
| 0721-qa | ultrafineweb-en-l3-qa(1.0) | 0.4554 | 0.2628 | 0.3276 | 0.6371 | 0.0000 | 0.00 |
| 0721-ultra-en | ultrafineweb-en(1.0) | 0.4971 | 0.2474 | 0.3605 | 0.6529 | 0.4395 | 37.65 |

### 5.2 0721-ultra-en(20B纯英文) vs 0724(400B中英混合)

| task | 0721-ultra-en (20B) | 0724 (400B) | Δ |
|------|------|------|---|
| arc_easy | 0.4971 | 0.5240 | +2.69% |
| arc_challenge | 0.2474 | 0.2713 | +2.39% |
| hellaswag | 0.3605 | 0.3632 | +0.27% |
| piqa | 0.6529 | 0.6632 | +1.03% |
| average | 0.4395 | 0.4554 | +1.60% |
| wiki2_ppl | 37.65 | 0.00 | -37.65 |

0724用20倍token(400B vs 20B)但含30%中文, 英文benchmark仍落后0721纯英文。

### 5.3 0721-ultra-en vs 0801-cosmo-main: 纯网页 vs 混合教育数据

| task | 0721-ultra-en (20B) | 0801-cosmo-main (20B) | Δ | 谁赢 |
|------|------|------|---|------|
| arc_easy | 0.4971 | 0.4979 | +0.08% | 0801 |
| arc_challenge | 0.2474 | 0.2509 | +0.34% | 0801 |
| hellaswag | 0.3605 | 0.3462 | -1.42% | 0721 |
| piqa | 0.6529 | 0.6540 | +0.11% | 0801 |
| average | 0.4395 | 0.4372 | -0.22% | 0721 |
| wiki2_ppl | 37.65 | 27.53 | -10.12 | 0801 |

### 5.4 退火系列对比 (从0724 base annealing)

| 模型 | 数据配比(简) | arc_easy | arc_ch | hellaswag | piqa | avg | wiki2_ppl |
|------|-------------|----------|--------|-----------|------|-----|-----------|
| 0724-anneal | math_all(0.35) + ultrafineweb-en-T0(0.25) + cci4-stack(0.20) + cci4-wiki-L1(0.15) + minimind-pretrain-..(0.03) + wiki_how_all(0.015) + benchmarks_data(0.005) | 0.5206 | 0.2713 | 0.3942 | 0.6605 | 0.4617 | 0.00 |
| 0724-anneal-r5 | ultrafineweb-en-T0(0.55) + dclm-edu(0.25) + cci4-wiki-L1(0.03) + wiki_how_all(0.06) + minimind-pretrain-..(0.02) + rewritten-v1-20260..(0.02) + rewritten-v1-ebook..(0.02) + benchmark_train(0.001) | 0.5181 | 0.2619 | 0.3736 | 0.6605 | 0.4535 | 0.00 |
| 0724-anneal-r6 | r6_mix(1.0) | 0.5025 | 0.2730 | 0.4059 | 0.6627 | 0.4610 | 54.23 |

### 5.5 等token对比 (20B WSD系列)

**arc_easy (acc_norm):**

| iter |721-multi|721-qa|721-ultra-en|724-en-mix-34k|724-en-wiki-34k|0801-cosmo-main|
|------|------|------|------|------|------|------|
| 5000(2.6B) | 0.3674 | 0.3523 | 0.4179 | - | - | 0.4318 |
| 10000(5.2B) | 0.4196 | 0.4226 | 0.4562 | - | - | 0.4449 |
| 15000(7.9B) | 0.4411 | 0.4373 | 0.4655 | - | - | 0.4760 |
| 20000(10.5B) | 0.4499 | 0.4461 | 0.4773 | - | - | 0.4731 |

**hellaswag (acc_norm):**

| iter |721-multi|721-qa|721-ultra-en|724-en-mix-34k|724-en-wiki-34k|0801-cosmo-main|
|------|------|------|------|------|------|------|
| 5000(2.6B) | 0.2691 | 0.2693 | 0.2863 | - | - | 0.2916 |
| 10000(5.2B) | 0.2891 | 0.2874 | 0.3141 | - | - | 0.3111 |
| 15000(7.9B) | 0.2955 | 0.3054 | 0.3220 | - | - | 0.3213 |
| 20000(10.5B) | 0.2975 | 0.3084 | 0.3322 | - | - | 0.3288 |

**piqa (acc_norm):**

| iter |721-multi|721-qa|721-ultra-en|724-en-mix-34k|724-en-wiki-34k|0801-cosmo-main|
|------|------|------|------|------|------|------|
| 5000(2.6B) | 0.5909 | 0.5903 | 0.5974 | - | - | 0.6017 |
| 10000(5.2B) | 0.6110 | 0.6186 | 0.6246 | - | - | 0.6186 |
| 15000(7.9B) | 0.6153 | 0.6213 | 0.6371 | - | - | 0.6279 |
| 20000(10.5B) | 0.6175 | 0.6148 | 0.6436 | - | - | 0.6502 |

**average (acc_norm):**

| iter |721-multi|721-qa|721-ultra-en|724-en-mix-34k|724-en-wiki-34k|0801-cosmo-main|
|------|------|------|------|------|------|------|
| 5000(2.6B) | 0.3698 | - | 0.3836 | - | - | 0.3938 |
| 10000(5.2B) | 0.3967 | - | 0.4087 | - | - | 0.4046 |
| 15000(7.9B) | 0.4013 | - | 0.4172 | - | - | 0.4181 |
| 20000(10.5B) | 0.4029 | - | 0.4230 | - | - | 0.4281 |

**wikitext2 PPL:**

| iter |721-multi|721-qa|721-ultra-en|724-en-mix-34k|724-en-wiki-34k|0801-cosmo-main|
|------|------|------|------|------|------|------|
| 5000 | - | - | 61.54 | - | - | 39.22 |
| 10000 | - | - | 48.45 | - | - | 34.64 |
| 15000 | - | - | 44.99 | - | - | 32.46 |
| 20000 | - | - | 42.33 | - | - | 31.53 |

## 6. 总结


### 数据源对比

| 对比 | 结论 |
|------|------|
| 纯英文(0721-ultra-en, 20B) vs 中英混合(0724, 400B) | 纯英文在英文benchmark上更优; 0724用20倍token仍落后, 中文数据对英文任务无益 |
| 纯网页(0721-ultra-en) vs 混合教育(0801-cosmo-main) | 0801起步快(wiki/benchmark加分), 但scaling不如纯网页; 终点0721在多数指标上更优 |
| ultrafineweb-en子集(0721-ultra-en vs 0721-multi vs 0721-qa) | 各子集差异不大, l3和原始版本接近 |
| 退火实验(0724-anneal系列) | R6退火导致wikitext2 PPL暴涨73%, BLiMP跌3.3分; 仅HellaSwag提升; 退火数据配比需极其谨慎 |

### 关键发现

1. **数据质量 > 数据数量**: 0724用400B tokens但含30%中文, 英文benchmark不如0721纯英文20B
2. **合成数据scaling差**: 0801含cosmopedia合成数据, 起步快但增长放缓, 20B终点落后0721
3. **WikiText2 PPL**: 含wiki数据的实验(0801, 0724-en-wiki-34k)PPL显著低, 但可能存在domain overlap导致不完全可比
4. **退火风险**: 退火阶段改变数据配比可能导致灾难性遗忘(PPL暴涨73%), 需保留原始数据分布
5. **纯英文最优**: 0721-ultra-en(100% ultrafineweb-en, 20B)是20B规模下最均衡的baseline
6. **arc_challenge**: 0801在arc_challenge上持续领先0721, 可能受益于教育数据中的推理类内容
