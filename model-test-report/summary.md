# 预训练实验汇总对比报告
生成时间: 2026-08-07 09:15
模型架构: qwen3-143M (30层, hidden=576, 9头, 3 GQA, vocab 64k)
Tokenizer: tokenizer_sp_v3_64k (61120 actual, padded 64000)
共 23 个实验

注: 0803-v1使用预混合数据目录GEN/pretrain_20B-main(含T0+wiki+diverse, 无blimp_grammar)
注: 0724-anneal-r6使用预混合目录GEN/r6_mix, 实际配比见详情: dclm-edu(0.50)+T0(0.15)+wiki(0.15)+blimp_grammar(0.001)等
注: 0724-anneal-r2含benchmarks_data(3%), BLiMP分数(91.6%)疑因数据污染, 不具备可比性

## 1. 数据配比对比

| # | 模型 | 数据配比 | target_tokens | train_iters | base_from |
|---|------|---------|--------------|-------------|-----------|
| 1 | 0721-multi | ultrafineweb-en-l3(1.0) | 20.0B | 38146 | fresh |
| 2 | 0721-qa | ultrafineweb-en-l3-qa(1.0) | 20.0B | 38146 | fresh |
| 3 | 0721-ultra-en | ultrafineweb-en(1.0) | 20.0B | 38146 | fresh |
| 4 | 0801-cosmo-main | pretrain_20B-main(预混合: T0+cosmo+wiki) | 20.0B | 38146 | fresh |
| 5 | 0803-v1 | pretrain_20B-main(预混合: T0+wiki+diverse) | 20.0B | 38146 | fresh |
| 6 | 0803-v2 | ultrafineweb-en-T0(0.9) + wiki_2026(0.045) + pg19-bin(0.02) + wiki_how_all(0.... | 20.0B | 38146 | fresh |
| 7 | 0721 | cci4-code-high-L1(0.065) + cci4-stack(0.0224) + cci4-wiki-L1(0.0298) + cosmop... | 100.0B | 190734 | fresh |
| 8 | 0806-fresh-100b | ultrafineweb-en-T0-hq(0.5) + dclm(0.35) + math_all(0.05) + ultrafineweb-zh(0.1) | 100.0B | 190734 | fresh |
| 9 | 0806-fresh-100b-new | ultrafineweb-en-T0-hq(0.53) + dclm(0.36) + finemath-4plus(0.01) + ultrafinewe... | 100.0B | 190734 | fresh |
| 10 | 0806-100b | finepdfs-edu(0.3115) + dclm(0.2908) + ultrafineweb-en-T0-hq(0.2077) + ultrafi... | 152.4B | 290734 | 0724-load-iter100k |
| 11 | 0724 | ultrafineweb-en-T0(0.6) + ultrafineweb-zh(0.3) + cci4-code-high-L1(0.05) + cc... | 400.0B | 762940 | 0724 |
| 12 | 0724-anneal | math_all(0.35) + ultrafineweb-en-T0(0.25) + cci4-stack(0.2) + cci4-wiki-L1(0.... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 13 | 0724-anneal-r2 | math_all(0.25) + ultrafineweb-en-l3(0.47) + cci4-wiki-L1(0.12) + cci4-stack(0... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 14 | 0724-anneal-r3 | ultrafineweb-en-l3(0.32) + ultrafineweb-en-l3-qa(0.15) + cci4-wiki-L1(0.12) +... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 15 | 0724-anneal-r4 | ultrafineweb-en-l3(0.47) + math_all(0.15) + cci4-wiki-L1(0.22) + cci4-stack(0... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 16 | 0724-anneal-r5 | ultrafineweb-en-T0(0.55) + dclm-edu(0.25) + cci4-wiki-L1(0.03) + wiki_how_all... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 17 | 0724-anneal-r6 | dclm-edu(0.50) + ultrafineweb-en-T0(0.15) + cci4-wiki-L1(0.15) + blimp_gramma... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 18 | 0724-anneal-r7 | ultrafineweb-en-T0(0.5149) + wiki_2026(0.1239) + pg19(0.0743) + cosmopedia-au... | 399.1B | 761294 | 0724-anneal-load-iter685k |
| 19 | 0724-anneal-r8 | ultrafineweb-en-T0-hq(0.6) + wiki_2026(0.15) + math_all(0.07) + pg19(0.05) + ... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 20 | 0724-anneal-r9 | finepdfs-edu(0.44) + dclm-edu(0.26) + ultrafineweb-en-T0-hq(0.18) + wiki_how_... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 21 | 0724-anneal-r10 | finepdfs-edu(0.36) + dclm(0.32) + ultrafineweb-en-T0-hq(0.16) + wiki_2026(0.0... | 379.1B | 723147 | 0724-anneal-load-iter685k |
| 22 | 0724-en-mix-34k | ultrafineweb-en(0.7) + ultrafineweb-en-l3(0.2) + ultrafineweb-en-l3-qa(0.1) | 20.0B | 38146 | 0724-load-iter34k |
| 23 | 0724-en-wiki-34k | ultrafineweb-en(0.9) + wikihow_qa(0.05) + cosmopedia-wikihow-L1(0.05) | 20.0B | 38146 | 0724-load-iter34k |

## 2. 各模型数据配比详情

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

### 0801-cosmo-main

配置: `20260801_qwen3-143M_GEN-cosmo_20B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/pretrain_20B-main |

### 0803-v1

配置: `20260803_qwen3-143M_GEN-v1_20B-wsd.yaml`

使用预混合数据目录, 含T0 90% + wiki/pg19/wikihow/swag/socialiqa 10% (无blimp_grammar)

| weight | data_dir |
|--------|----------|
| 1.0 | GEN/pretrain_20B-main (预混合) |

### 0803-v2

配置: `20260803_qwen3-143M_GEN-v2_20B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 0.9 | GEN/ultrafineweb-en-T0 |
| 0.045 | GEN/wiki_2026 |
| 0.02 | GEN/pg19-bin |
| 0.016 | GEN/wiki_how_all |
| 0.008 | GEN/babylm-100M |
| 0.004 | GEN/benchmark_train |
| 0.003 | GEN/blimp_grammar |
| 0.002 | GEN/swag |
| 0.002 | GEN/socialiqa |

### 0721

配置: `20260721_qwen3-143M_GEN-all_100B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 0.065 | GEN/cci4-code-high-L1 |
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

### 0806-fresh-100b

配置: `20260806_qwen3-143M_ultrafineweb-en-T0-hq_dclm_190734it.yaml`

| weight | data_dir |
|--------|----------|
| 0.5 | GEN/ultrafineweb-en-T0-hq |
| 0.35 | GEN/dclm |
| 0.05 | GEN/math_all |
| 0.1 | GEN/ultrafineweb-zh |

### 0806-fresh-100b-new

配置: `20260806_qwen3-143M_fresh_100B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 0.53 | GEN/ultrafineweb-en-T0-hq |
| 0.36 | GEN/dclm |
| 0.01 | GEN/finemath-4plus |
| 0.1 | GEN/ultrafineweb-zh |

### 0806-100b

配置: `20260806_qwen3-143M_finepdfs-edu_dclm_290734it.yaml`

| weight | data_dir |
|--------|----------|
| 0.3115 | GEN/finepdfs-edu |
| 0.2908 | GEN/dclm |
| 0.2077 | GEN/ultrafineweb-en-T0-hq |
| 0.15 | GEN/ultrafineweb-zh |
| 0.04 | GEN/wiki_2026 |

### 0724

配置: `20260724_qwen3-143M_GEN-all_400B-wsd.yaml`

| weight | data_dir |
|--------|----------|
| 0.6 | GEN/ultrafineweb-en-T0 |
| 0.3 | GEN/ultrafineweb-zh |
| 0.05 | GEN/cci4-code-high-L1 |
| 0.05 | GEN/cci4-wiki-L1 |

### 0724-anneal

配置: `20260727_anneal_0724_iter685k.yaml`

| weight | data_dir |
|--------|----------|
| 0.35 | GEN/math_all |
| 0.25 | GEN/ultrafineweb-en-T0 |
| 0.2 | GEN/cci4-stack |
| 0.15 | GEN/cci4-wiki-L1 |
| 0.03 | GEN/minimind-pretrain-t2t |
| 0.015 | GEN/wiki_how_all |
| 0.005 | GEN/benchmarks_data |

### 0724-anneal-r2

配置: `20260727_anneal_r2_0724_iter685k.yaml`

| weight | data_dir |
|--------|----------|
| 0.25 | GEN/math_all |
| 0.47 | GEN/ultrafineweb-en-l3 |
| 0.12 | GEN/cci4-wiki-L1 |
| 0.05 | GEN/cci4-stack |
| 0.03 | GEN/cosmopedia-stanford-L1 |
| 0.03 | GEN/wiki_how_all |
| 0.02 | GEN/minimind-pretrain-t2t |
| 0.03 | GEN/benchmarks_data |

### 0724-anneal-r3

配置: `20260729_anneal_r3_0724_iter685k.yaml`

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

### 0724-anneal-r4

配置: `20260729_anneal_r4_0724_iter685k.yaml`

| weight | data_dir |
|--------|----------|
| 0.47 | GEN/ultrafineweb-en-l3 |
| 0.15 | GEN/math_all |
| 0.22 | GEN/cci4-wiki-L1 |
| 0.05 | GEN/cci4-stack |
| 0.045 | GEN/cosmopedia-stanford-L1 |
| 0.045 | GEN/wiki_how_all |
| 0.02 | GEN/minimind-pretrain-t2t |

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

### 0724-anneal-r6

配置: `20260730_anneal_r6_0724_iter685k.yaml`

主配置使用预混合目录GEN/r6_mix(1.0). 实际配比见配置2:
配置2: `20260730_qwen3-143M_dclm-edu_ultrafineweb-en-T0_723147it.yaml`

| weight | data_dir |
|--------|----------|
| 0.5 | GEN/dclm-edu |
| 0.15 | GEN/ultrafineweb-en-T0 |
| 0.15 | GEN/cci4-wiki-L1 |
| 0.01 | GEN/benchmark_train |
| 0.03 | GEN/wiki_how_all |
| 0.06 | GEN/minimind-pretrain-t2t |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.02 | GEN/rewritten-v1-ebook-20260711 |
| 0.001 | GEN/blimp_grammar |

### 0724-anneal-r7

配置: `20260803_anneal_r7_0724_iter685k.yaml`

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

### 0724-anneal-r8

配置: `20260804_anneal_r8_0724_iter685k.yaml`

| weight | data_dir |
|--------|----------|
| 0.6 | GEN/ultrafineweb-en-T0-hq |
| 0.15 | GEN/wiki_2026 |
| 0.07 | GEN/math_all |
| 0.05 | GEN/pg19 |
| 0.03 | GEN/wiki_how_all |
| 0.04 | GEN/minimind-pretrain-t2t |
| 0.03 | GEN/ultrafineweb-zh-l3 |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.01 | GEN/rewritten-v1-ebook-20260711 |
| 0.003 | GEN/benchmark_train |
| 0.002 | GEN/swag |

### 0724-anneal-r9

配置: `20260804_anneal_r9_0724_iter685k.yaml`

| weight | data_dir |
|--------|----------|
| 0.44 | GEN/finepdfs-edu |
| 0.26 | GEN/dclm-edu |
| 0.18 | GEN/ultrafineweb-en-T0-hq |
| 0.02 | GEN/wiki_how_all |
| 0.04 | GEN/minimind-pretrain-t2t |
| 0.03 | GEN/ultrafineweb-zh-l3 |
| 0.02 | GEN/rewritten-v1-20260706 |
| 0.01 | GEN/rewritten-v1-ebook-20260711 |

### 0724-anneal-r10

配置: `20260804_anneal_r10_0724_iter685k.yaml`

| weight | data_dir |
|--------|----------|
| 0.36 | GEN/finepdfs-edu |
| 0.32 | GEN/dclm |
| 0.16 | GEN/ultrafineweb-en-T0-hq |
| 0.05 | GEN/wiki_2026 |
| 0.02 | GEN/wikihow_qa |
| 0.03 | GEN/minimind-pretrain-t2t |
| 0.03 | GEN/ultrafineweb-zh-l3 |
| 0.01 | GEN/rewritten-v1-20260706 |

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

## 3. 终点评测对比

各模型最终checkpoint的评测分数(acc, 合并最近多次eval结果):

| task | 0721-multi | 0721-qa | 0721-ultra-en | 0801-cosmo-main | 0803-v1 | 0803-v2 | 0721 | 0806-fresh-100b | 0806-fresh-100b-new | 0806-100b | 0724 | 0724-anneal | 0724-anneal-r2 | 0724-anneal-r3 | 0724-anneal-r4 | 0724-anneal-r5 | 0724-anneal-r6 | 0724-anneal-r7 | 0724-anneal-r8 | 0724-anneal-r9 | 0724-anneal-r10 | 0724-en-mix-34k | 0724-en-wiki-34k |
|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|
| avg | 0.4142 | - | - | 0.4365 | 0.4147 | 0.4387 | 0.4299 | 0.4491 | 0.4315 | 0.4311 | 0.4457 | 0.4543 | 0.4871 | 0.4344 | 0.4388 | 0.4420 | 0.4448 | 0.4411 | 0.4537 | 0.4499 | 0.4466 | 0.4371 | 0.4423 |
| arc_e | 0.5093 | 0.5067 | 0.5657 | 0.5551 | 0.5101 | 0.5501 | 0.5370 | 0.5783 | 0.5518 | 0.5459 | 0.5636 | 0.5804 | 0.5909 | 0.5404 | 0.5391 | 0.5556 | 0.5299 | 0.5501 | 0.5766 | 0.5842 | 0.5741 | 0.5715 | 0.5715 |
| arc_c | 0.2329 | 0.2346 | 0.2389 | 0.2329 | 0.2176 | 0.2253 | 0.2372 | 0.2560 | 0.2304 | 0.2355 | 0.2381 | 0.2398 | 0.2841 | 0.2381 | 0.2432 | 0.2321 | 0.2406 | 0.2423 | 0.2500 | 0.2363 | 0.2355 | 0.2210 | 0.2244 |
| hella | 0.2874 | 0.3013 | 0.3047 | 0.3087 | 0.2952 | 0.3200 | 0.3051 | 0.3113 | 0.2985 | 0.3031 | 0.3141 | 0.3306 | 0.3691 | 0.3154 | 0.3161 | 0.3195 | 0.3421 | 0.3163 | 0.3262 | 0.3146 | 0.3173 | 0.3036 | 0.3096 |
| piqa | 0.6273 | 0.6469 | 0.6458 | 0.6491 | 0.6360 | 0.6594 | 0.6404 | 0.6507 | 0.6453 | 0.6398 | 0.6670 | 0.6665 | 0.7040 | 0.6736 | 0.6567 | 0.6610 | 0.6665 | 0.6556 | 0.6621 | 0.6643 | 0.6594 | 0.6523 | 0.6638 |
| blimp | - | - | - | 0.7737 | 0.7841 | 0.7877 | - | 0.7831 | 0.7841 | 0.7872 | 0.7751 | - | 0.9161 | 0.7660 | - | - | 0.7538 | 0.7782 | 0.7558 | 0.7768 | 0.7834 | - | - |
| arith | - | - | - | 0.3250 | 0.3410 | 0.3070 | - | - | - | - | - | 0.3730 | 0.7230 | 0.3720 | 0.3690 | 0.4370 | - | 0.3480 | 0.3640 | 0.3570 | 0.3610 | - | - |
| wiki2 | - | - | - | 27.53 | 30.96 | 31.44 | - | 34.15 | 39.67 | 31.58 | - | - | 16.77 | 32.19 | 32.18 | - | 54.23 | 28.60 | 28.42 | 30.35 | 28.28 | - | - |
| **iter** | 38146 | 38146 | 38146 | 38146 | 38146 | 38146 | 190734 | 110000 | 35000 | 135000 | 762940 | 723147 | 698000 | 694000 | 700000 | 702000 | 723147 | 710000 | 723147 | 720000 | 723147 | 38146 | 38146 |
| **tokens** | 20.0B | 20.0B | 20.0B | 20.0B | 20.0B | 20.0B | 100.0B | 57.7B | 18.4B | 70.8B | 400.0B | 379.1B | 366.0B | 363.9B | 367.0B | 368.1B | 379.1B | 372.2B | 379.1B | 377.5B | 379.1B | 20.0B | 20.0B |

## 4. 各指标历史最高分

| task | 0721-multi | 0721-qa | 0721-ultra-en | 0801-cosmo-main | 0803-v1 | 0803-v2 | 0721 | 0806-fresh-100b | 0806-fresh-100b-new | 0806-100b | 0724 | 0724-anneal | 0724-anneal-r2 | 0724-anneal-r3 | 0724-anneal-r4 | 0724-anneal-r5 | 0724-anneal-r6 | 0724-anneal-r7 | 0724-anneal-r8 | 0724-anneal-r9 | 0724-anneal-r10 | 0724-en-mix-34k | 0724-en-wiki-34k |
|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|------|
| avg | 0.4160@38000 | - | - | 0.4365@38146 | 0.4174@20000 | 0.4387@38146 | 0.4300@190000 | 0.4491@110000 | 0.4315@35000 | 0.4316@125000 | 0.4476@750000 | 0.4576@716000 | 0.4871@698000 | 0.4382@686000 | 0.4397@698000 | 0.4467@690000 | 0.4488@720000 | 0.4411@710000 | 0.4590@722000 | 0.4508@700000 | 0.4491@722000 | 0.4391@38000 | 0.4436@38000 |
| arc_e | 0.5164@38000 | 0.5067@38146 | 0.5715@36000 | 0.5551@38146 | 0.5135@15000 | 0.5501@38146 | 0.5396@185000 | 0.5888@105000 | 0.5518@35000 | 0.5497@110000 | 0.5791@730000 | 0.5821@716000 | 0.5951@694000 | 0.5480@692000 | 0.5505@686000 | 0.5707@690000 | 0.5602@686000 | 0.5581@700000 | 0.5888@710000 | 0.5842@720000 | 0.5791@722000 | 0.5758@38000 | 0.5715@38146 |
| arc_c | 0.2329@31000 | 0.2346@38146 | 0.2389@38146 | 0.2346@30000 | 0.2253@20000 | 0.2253@38146 | 0.2457@90000 | 0.2560@110000 | 0.2346@25000 | 0.2355@135000 | 0.2534@590000 | 0.2585@690000 | 0.2884@692000 | 0.2406@688000 | 0.2449@690000 | 0.2381@690000 | 0.2500@712000 | 0.2423@710000 | 0.2577@722000 | 0.2466@700000 | 0.2457@686000 | 0.2270@38000 | 0.2321@35000 |
| hella | 0.2891@36000 | 0.3013@38146 | 0.3047@38146 | 0.3087@38146 | 0.2976@20000 | 0.3200@38146 | 0.3051@190734 | 0.3113@110000 | 0.2985@35000 | 0.3031@135000 | 0.3149@735000 | 0.3347@722000 | 0.3691@698000 | 0.3156@688000 | 0.3161@700000 | 0.3195@702000 | 0.3421@723147 | 0.3179@705000 | 0.3262@723147 | 0.3178@708000 | 0.3180@720000 | 0.3052@37000 | 0.3106@38000 |
| piqa | 0.6328@22000 | 0.6507@35000 | 0.6556@26000 | 0.6491@38146 | 0.6409@15000 | 0.6594@38146 | 0.6496@38146 | 0.6529@85000 | 0.6453@35000 | 0.6442@125000 | 0.6670@750000 | 0.6757@706000 | 0.7040@698000 | 0.6736@694000 | 0.6670@692000 | 0.6676@698000 | 0.6714@688000 | 0.6665@690000 | 0.6714@720000 | 0.6697@686000 | 0.6676@712000 | 0.6523@38146 | 0.6638@38146 |
| blimp | - | - | - | 0.7737@38146 | 0.7841@38146 | 0.7877@38146 | - | 0.7965@65000 | 0.7841@35000 | 0.7891@125000 | 0.7773@730000 | 0.7743@690000 | 0.9184@696000 | 0.7709@686000 | - | - | 0.7864@686000 | 0.7793@690000 | 0.7753@686000 | 0.7851@686000 | 0.7892@704000 | - | - |
| arith | - | - | - | 0.3580@10000 | 0.3520@10000 | 0.3590@5000 | - | - | - | - | - | 0.3830@706000 | 0.7230@698000 | 0.3720@690000 | 0.3690@700000 | 0.4370@702000 | - | 0.3870@705000 | 0.3800@690000 | 0.3840@714000 | 0.3780@692000 | - | - |
| wiki2 | - | - | - | 27.53@38146 | 30.96@25000 | 31.44@38146 | - | 33.91@95000 | 39.67@35000 | 31.58@135000 | - | - | 16.77@698000 | 32.19@690000 | 32.18@700000 | - | 31.34@686000 | 28.60@710000 | 28.42@723147 | 30.30@716000 | 28.28@723147 | - | - |
| obqa | - | - | - | - | - | - | - | - | - | - | 0.1940@605000 | - | - | - | - | - | - | - | - | - | - | - | - |

## 5. 关键对比分析

### 5.1 20B Fresh WSD系列对比

| 模型 | 数据 | arc_e | arc_c | hella | piqa | avg | blimp | arith | wiki2 |
|------|------|-------|-------|-------|------|-----|-------|-------|-------|
| 0721-multi | ultrafineweb-en-l3(1.0) | 0.5093 | 0.2329 | 0.2874 | 0.6273 | 0.4142 | - | - | - |
| 0721-qa | ultrafineweb-en-l3-qa(1.0) | 0.5067 | 0.2346 | 0.3013 | 0.6469 | - | - | - | - |
| 0721-ultra-en | ultrafineweb-en(1.0) | 0.5657 | 0.2389 | 0.3047 | 0.6458 | - | - | - | - |
| 0801-cosmo-main | pretrain_20B-main(预混合) | 0.5551 | 0.2329 | 0.3087 | 0.6491 | 0.4365 | 0.7737 | 0.3250 | 27.53 |
| 0803-v1 | pretrain_20B-main(预混合) | 0.5101 | 0.2176 | 0.2952 | 0.6360 | 0.4147 | 0.7841 | 0.3410 | 30.96 |
| 0803-v2 | ultrafineweb-en-T0(0.9) + wiki_2026(0... | 0.5501 | 0.2253 | 0.3200 | 0.6594 | 0.4387 | 0.7877 | 0.3070 | 31.44 |

### 5.2 100B规模对比

| 模型 | 数据(简) | tokens | arc_e | arc_c | hella | piqa | avg | blimp | wiki2 |
|------|---------|--------|-------|-------|-------|------|-----|-------|-------|
| 0721 | cci4-code-high-L1(0.065) + cci4-... | 100B | 0.5370 | 0.2372 | 0.3051 | 0.6404 | 0.4299 | - | - |
| 0806-fresh-100b | ultrafineweb-en-T0-hq(0.5) + dcl... | 58B | 0.5783 | 0.2560 | 0.3113 | 0.6507 | 0.4491 | 0.7831 | 34.15 |
| 0806-fresh-100b-new | ultrafineweb-en-T0-hq(0.53) + dc... | 18B | 0.5518 | 0.2304 | 0.2985 | 0.6453 | 0.4315 | 0.7841 | 39.67 |
| 0806-100b | finepdfs-edu(0.3115) + dclm(0.29... | 71B | 0.5459 | 0.2355 | 0.3031 | 0.6398 | 0.4311 | 0.7872 | 31.58 |

### 5.3 退火系列对比 (从0724 base 685k annealing)

| 模型 | 数据配比(简) | arc_e | arc_c | hella | piqa | avg | blimp | arith | wiki2 |
|------|-------------|-------|-------|-------|------|-----|-------|-------|-------|
| 0724-anneal | math_all(0.35) + ultrafineweb-en-T0(0.25) + cci... | 0.5804 | 0.2398 | 0.3306 | 0.6665 | 0.4543 | - | 0.3730 | - |
| 0724-anneal-r2 | math_all(0.25) + ultrafineweb-en-l3(0.47) + cci... | 0.5909 | 0.2841 | 0.3691 | 0.7040 | 0.4871 | 0.9161 | 0.7230 | 16.77 |
| 0724-anneal-r3 | ultrafineweb-en-l3(0.32) + ultrafineweb-en-l3-q... | 0.5404 | 0.2381 | 0.3154 | 0.6736 | 0.4344 | 0.7660 | 0.3720 | 32.19 |
| 0724-anneal-r4 | ultrafineweb-en-l3(0.47) + math_all(0.15) + cci... | 0.5391 | 0.2432 | 0.3161 | 0.6567 | 0.4388 | - | 0.3690 | 32.18 |
| 0724-anneal-r5 | ultrafineweb-en-T0(0.55) + dclm-edu(0.25) + cci... | 0.5556 | 0.2321 | 0.3195 | 0.6610 | 0.4420 | - | 0.4370 | - |
| 0724-anneal-r6 | dclm-edu(0.50)+T0(0.15)+wiki(0.15)+blimp_gramma... | 0.5299 | 0.2406 | 0.3421 | 0.6665 | 0.4448 | 0.7538 | - | 54.23 |
| 0724-anneal-r7 | ultrafineweb-en-T0(0.5149) + wiki_2026(0.1239) ... | 0.5501 | 0.2423 | 0.3163 | 0.6556 | 0.4411 | 0.7782 | 0.3480 | 28.60 |
| 0724-anneal-r8 | ultrafineweb-en-T0-hq(0.6) + wiki_2026(0.15) + ... | 0.5766 | 0.2500 | 0.3262 | 0.6621 | 0.4537 | 0.7558 | 0.3640 | 28.42 |
| 0724-anneal-r9 | finepdfs-edu(0.44) + dclm-edu(0.26) + ultrafine... | 0.5842 | 0.2363 | 0.3146 | 0.6643 | 0.4499 | 0.7768 | 0.3570 | 30.35 |
| 0724-anneal-r10 | finepdfs-edu(0.36) + dclm(0.32) + ultrafineweb-... | 0.5741 | 0.2355 | 0.3173 | 0.6594 | 0.4466 | 0.7834 | 0.3610 | 28.28 |

### 5.4 退火进度对比 (关键checkpoint)

Base 0724 at iter 685k: avg=0.4498, arc_e=0.5234, arc_c=0.2756, hella=0.3609, piqa=0.6529, blimp=0.7352, wiki2=0.00

#### Average (acc) at key iterations:

| iter | 0724-anneal | 0724-anneal-r2 | 0724-anneal-r3 | 0724-anneal-r4 | 0724-anneal-r5 | 0724-anneal-r6 | 0724-anneal-r7 | 0724-anneal-r8 | 0724-anneal-r9 | 0724-anneal-r10 |
|------|------|------|------|------|------|------|------|------|------|------|
| 686000 | 0.4461 | 0.4589 | 0.4382 | 0.4388 | 0.4391 | 0.4453 | - | 0.4439 | 0.4479 | 0.4470 |
| 690000 | 0.4514 | 0.4756 | 0.4344 | 0.4374 | 0.4467 | - | 0.4403 | 0.4456 | 0.4417 | 0.4420 |
| 696000 | 0.4512 | 0.4835 | - | 0.4370 | 0.4421 | 0.4439 | - | 0.4487 | 0.4462 | 0.4438 |
| 704000 | 0.4548 | - | - | - | - | 0.4449 | - | 0.4505 | 0.4486 | 0.4459 |
| 723147 | 0.4543 | - | - | - | - | 0.4448 | - | 0.4537 | - | 0.4466 |

### 5.5 BLiMP对比 (acc)

| 模型 | BLiMP最高 | @iter | BLiMP终点 | @iter | 备注 |
|------|---------|-------|----------|-------|------|
| 0801-cosmo-main | 0.7737 | 38146 | 0.7737 | 38146 |  |
| 0803-v1 | 0.7841 | 38146 | 0.7841 | 38146 |  |
| 0803-v2 | 0.7877 | 38146 | 0.7877 | 38146 |  |
| 0806-fresh-100b | 0.7965 | 65000 | 0.7831 | 110000 |  |
| 0806-fresh-100b-new | 0.7841 | 35000 | 0.7841 | 35000 |  |
| 0806-100b | 0.7891 | 125000 | 0.7872 | 135000 |  |
| 0724 | 0.7773 | 730000 | 0.7751 | 762940 |  |
| 0724-anneal | 0.7743 | 690000 | 0.7720 | 706000 |  |
| 0724-anneal-r2 | 0.9184 | 696000 | 0.9161 | 698000 | ⚠️疑benchmark_data污染 |
| 0724-anneal-r3 | 0.7709 | 686000 | 0.7660 | 690000 |  |
| 0724-anneal-r6 | 0.7864 | 686000 | 0.7538 | 723147 | 含blimp_grammar(0.001) |
| 0724-anneal-r7 | 0.7793 | 690000 | 0.7782 | 710000 |  |
| 0724-anneal-r8 | 0.7753 | 686000 | 0.7558 | 723147 |  |
| 0724-anneal-r9 | 0.7851 | 686000 | 0.7768 | 720000 |  |
| 0724-anneal-r10 | 0.7892 | 704000 | 0.7834 | 723147 |  |

### 5.6 HellaSwag对比 (acc)

| 模型 | HS最高 | @iter | HS终点 | @iter |
|------|-------|-------|--------|-------|
| 0721-multi | 0.2891 | 36000 | 0.2874 | 38146 |
| 0721-qa | 0.3013 | 38146 | 0.3013 | 38146 |
| 0721-ultra-en | 0.3047 | 38146 | 0.3047 | 38146 |
| 0801-cosmo-main | 0.3087 | 38146 | 0.3087 | 38146 |
| 0803-v1 | 0.2976 | 20000 | 0.2952 | 25000 |
| 0803-v2 | 0.3200 | 38146 | 0.3200 | 38146 |
| 0721 | 0.3051 | 190734 | 0.3051 | 190734 |
| 0806-fresh-100b | 0.3113 | 110000 | 0.3113 | 110000 |
| 0806-fresh-100b-new | 0.2985 | 35000 | 0.2985 | 35000 |
| 0806-100b | 0.3031 | 135000 | 0.3031 | 135000 |
| 0724 | 0.3149 | 735000 | 0.3141 | 762940 |
| 0724-anneal | 0.3347 | 722000 | 0.3306 | 723147 |
| 0724-anneal-r2 | 0.3691 | 698000 | 0.3691 | 698000 |
| 0724-anneal-r3 | 0.3156 | 688000 | 0.3154 | 690000 |
| 0724-anneal-r4 | 0.3161 | 700000 | 0.3161 | 700000 |
| 0724-anneal-r5 | 0.3195 | 702000 | 0.3195 | 702000 |
| 0724-anneal-r6 | 0.3421 | 723147 | 0.3421 | 723147 |
| 0724-anneal-r7 | 0.3179 | 705000 | 0.3163 | 710000 |
| 0724-anneal-r8 | 0.3262 | 723147 | 0.3262 | 723147 |
| 0724-anneal-r9 | 0.3178 | 708000 | 0.3146 | 720000 |
| 0724-anneal-r10 | 0.3180 | 720000 | 0.3173 | 723147 |
| 0724-en-mix-34k | 0.3052 | 37000 | 0.3036 | 38146 |
| 0724-en-wiki-34k | 0.3106 | 38000 | 0.3096 | 38146 |

## 6. 总结


### 数据源对比

| 对比 | 结论 |
|------|------|
| 20B纯英文(0721-ultra-en) vs 400B中英混合(0724) | 0724用20倍token仍含30%中文, 英文benchmark落后0721纯英文20B |
| 纯网页(0721-ultra-en) vs 混合教育(0801-cosmo-main) | 0801起步快(wiki加分), 但scaling不如纯网页; 20B终点0721更优 |
| 0803-v1(pre-mixed,无blimp_grammar) vs 0803-v2(显式配比+blimp_grammar) | blimp_grammar有害, v1在BLiMP上略优(78.4% vs 78.8%但v2有更多数据) |
| 0806-fresh-100b(T0-hq+dclm+math) vs 0806-fresh-100b-new(T0-hq+dclm+finemath) | 新版用finemath-4plus替代math_all, 18B前数据相似 |
| 0806-100b(resume, FinePDFs+DCLM) vs 0806-fresh-100b | FinePDFs替代部分T0-hq, PPL改善但MCQ略低 |
| 退火实验(r2-r10) | r2有benchmark_data污染(BLiMP=91.6%远超其他); r8最均衡; r9/r10用FinePDFs |

### 关键发现

1. **数据质量 > 数据数量**: 0724用400B tokens但含30%中文, 英文benchmark不如0721纯英文20B
2. **合成数据scaling差**: 0801含cosmopedia合成数据, 起步快但增长放缓, 20B终点落后0721
3. **退火数据配比极其重要**: r2含benchmarks_data(3%)导致BLiMP飙升至91.6%(疑污染); 其他实验BLiMP在75-79%
4. **r8退火最均衡**: T0-hq(60%)+wiki(15%)+math(7%)+pg19(5%)+wikihow(3%), avg=0.4537, HS=32.6%, BLiMP=75.6%
5. **r6退火HS最高**: dclm-edu(50%)+T0(15%)+wiki(15%), HS=34.2%(退火系列最高), 但BLiMP降至75.4%
6. **FinePDFs效果**: r10/r9使用FinePDFs-Edu, PPL改善(28.3 vs 28.4)但MCQ benchmark提升有限
7. **100B fresh**: 0806-fresh-100b(T0-hq+dclm+math+zh)在57.7B时avg=0.4491, 接近0724(400B)的0.4476@750k
8. **wikitext2 PPL**: 含wiki数据的实验PPL显著低; r6退火PPL暴涨至54.2(原0724无wiki)
9. **BLiMP与HellaSwag退火权衡**: r6 BLiMP峰值78.6%@686k后降至75.4%, HS持续上升至34.2%
10. **0803-v2 blimp_grammar有害**: 添加blimp_grammar(0.3%)后BLiMP仅78.8%, 低于0806-fresh-100b的79.7%
