#!/usr/bin/env bash
# Launch the single 14B vLLM server on Box B (the dedicated LLM box, one L40S).
#
# Binds 0.0.0.0:8000 so the app host can reach it across the VPC.
# The security group is what restricts who may actually connect to port 8000
# (only Box A's SG / the VPC CIDR), so binding 0.0.0.0 here is safe.
#
# Usage:   deploy/run_vllm_box_b.sh
# Requires: vLLM installed in ~/llm-venv  and  HF_TOKEN exported.
set -euo pipefail

# Model id MUST match LLM_MODEL in Box A's .env.
MODEL="${LLM_MODEL:-Qwen/Qwen3-14B-FP8}"
# Absolute path to the vllm binary inside the LLM venv (override if different).
VLLM_BIN="${VLLM_BIN:-/home/ubuntu/llm-venv/bin/vllm}"

# Lets the CUDA allocator grow/reclaim fragmented blocks; avoids OOM on transient
# activation spikes when the card is nearly full with 14B weights + KV cache.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "$VLLM_BIN" serve "$MODEL" \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.60 \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --guided-decoding-backend xgrammar \
  --max-num-seqs 4
