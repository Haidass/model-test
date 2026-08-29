#!/bin/bash
# Run arithmark eval with fp32 (no --bf16 flag)
set -o pipefail

source /root/miniconda3/etc/profile.d/conda.sh
conda activate ms

source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh 2>/dev/null
source /usr/local/Ascend/driver/bin/setenv.bash 2>/dev/null
for f in /usr/local/Ascend/cann/nnal/atb/*/atb/set_env.sh; do source "$f" 2>/dev/null; done
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver/:$LD_LIBRARY_PATH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0

cd /mnt/models/CODE/MindSpeed-LLM-v2.3.0

torchrun --nproc_per_node 1 --nnodes 1 --node_rank 0 \
  --master_addr localhost --master_port 29001 \
  evaluation.py \
  --no-chat-template \
  --task-data-path /mnt/models/BENCHMARKS/arithmark/test \
  --task arithmark_ll \
  --num-fewshot 0 \
  --evaluation-batch-size 128 \
  --use-mcore-models \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --expert-model-parallel-size 1 \
  --load /tmp/eval_iter_0692000_npu0_fp32 \
  --num-layers 30 --hidden-size 576 --num-attention-heads 9 --ffn-hidden-size 1536 \
  --max-position-embeddings 4096 --seq-length 4096 --make-vocab-size-divisible-by 1 \
  --padded-vocab-size 64000 --rotary-base 100000 --micro-batch-size 1 \
  --disable-bias-linear --swiglu \
  --tokenizer-type PretrainedFromHF \
  --tokenizer-name-or-path /mnt/models/TOKENIZER_GEN/tokenizer_sp_v3_64k \
  --normalization RMSNorm --position-embedding-type rope --norm-epsilon 1e-6 \
  --hidden-dropout 0 --attention-dropout 0 --no-gradient-accumulation-fusion \
  --attention-softmax-in-fp32 --exit-on-missing-checkpoint --no-masked-softmax-fusion \
  --group-query-attention --num-query-groups 3 --seed 42 \
  --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
  --kv-channels 64 --qk-layernorm --use-rotary-position-embeddings \
  2>&1 | tee /mnt/models/CODE/MindSpeed-LLM-v2.3.0/logs/eval_arithmark_fp32_iter692k.log
