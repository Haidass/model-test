#!/bin/bash
# ============================================================
# model-test — 358.2B 3-stage training evaluation
#
# Usage:
#   bash run_eval_358b.sh              # 全部评测 + 画图
#   bash run_eval_358b.sh --eval-only  # 只评测, 不画图
#   bash run_eval_358b.sh --plot-only   # 只画图 (需已有评测结果)
#   bash run_eval_358b.sh --scores      # 只输出分数表
#   bash run_eval_358b.sh --list        # 列出可用 checkpoints
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-all}"
case "$MODE" in
  --eval-only)
    echo "=== 1. 单模型评测: 0809-fresh-358b ==="
    python3 run.py configs/0809-fresh-358b.yaml --eval-only
    echo ""
    echo "=== 2. 对比评测: 358b vs 100b ==="
    python3 run.py configs/compare_358b_vs_100b.yaml --eval-only
    ;;
  --plot-only)
    echo "=== 1. 单模型画图: 0809-fresh-358b ==="
    python3 run.py configs/0809-fresh-358b.yaml --plot-only
    echo ""
    echo "=== 2. 对比画图: 358b vs 100b ==="
    python3 run.py configs/compare_358b_vs_100b.yaml --plot-only
    echo ""
    echo "=== 3. 对比画图: 358b vs 400b ==="
    python3 run.py configs/compare_358b_vs_400b.yaml --plot-only
    ;;
  --scores)
    echo "=== 分数表: 0809-fresh-358b ==="
    python3 run.py configs/0809-fresh-358b.yaml --scores
    echo ""
    echo "=== 分数表: 358b vs 100b ==="
    python3 run.py configs/compare_358b_vs_100b.yaml --scores
    ;;
  --list)
    echo "=== Checkpoints: 0809-fresh-358b ==="
    python3 run.py configs/0809-fresh-358b.yaml --list-checkpoints
    ;;
  all|*)
    echo "=== 1. 单模型评测+画图: 0809-fresh-358b ==="
    python3 run.py configs/0809-fresh-358b.yaml
    echo ""
    echo "=== 2. 对比评测+画图: 358b vs 100b ==="
    python3 run.py configs/compare_358b_vs_100b.yaml
    echo ""
    echo "=== 3. 对比画图: 358b vs 400b ==="
    python3 run.py configs/compare_358b_vs_400b.yaml --plot-only
    ;;
esac

echo ""
echo "=== 评测完成 ==="
echo "评测结果: /mnt/models/00_TRAIN_RES/0809-fresh-386b-lr1.5e-3/eval_results/"
echo "对比图: comparison_output-358b-vs-100b/ 和 comparison_output-358b-vs-400b/"
