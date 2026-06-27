# model-test

模型测评配置与结果分析仓库。

> 实际评测代码在 MindspeedLLM 仓库的 evaluation.py 中，本仓库存放测评配置、测试集引用和结果分析。

## 目录结构

```
model-test/
├── test_qwen_0409.py    # 现有测试脚本
├── configs/             # 测评配置 (后续添加)
├── results/             # 测评结果 (按实验ID组织，后续添加)
└── README.md
```

## 评测方式

使用 MindspeedLLM 内置评测代码，直接对 Megatron 格式 checkpoint 评测：

```bash
# 在 MindspeedLLM 目录下运行
python evaluation.py --model-path /mnt/models/xxx/iter_0065000 --task hellaswag
```

## 关联仓库

- MindspeedLLM: 评测代码 (evaluation.py)
- model-management: 评测结果记录和模型管理
