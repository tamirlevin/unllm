#!/usr/bin/env bash
# ============================================================================
# scripts/chat-4b.sh — one-command chat with Qwen3-4B Q4_0.
#
# Default : bare-metal micro-VM (the science experiment), 3 GiB RAM, 4 vCPUs.
# PHASE1=1: Linux build/asm-llm --chat (no QEMU, handy while iterating).
#
# Override with ASM_LLM_MODEL / ASM_LLM_RAM / ASM_LLM_SMP / ASM_LLM_ACCEL.
# Extra arguments are forwarded to the underlying CLI (e.g. --think).
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${ASM_LLM_MODEL:-models/qwen3-4b-q4_0.asmbin}"
RAM="${ASM_LLM_RAM:-3G}"
SMP="${ASM_LLM_SMP:-4}"
ACCEL="${ASM_LLM_ACCEL:-auto}"

if [[ "${PHASE1:-0}" == "1" ]]; then
    exec ./build/asm-llm -m "$MODEL" --chat -t "$SMP" "$@"
fi

if [[ ! -f "$MODEL" ]]; then
    echo "error: model not found: $MODEL (run QUANT=q4_0 scripts/ci_fetch_model.sh 4b)" >&2
    exit 2
fi

# The generic loader writes the model into guest RAM; make sure it fits,
# leaving ~900 MiB for the KV-cache arena and kernel.
model_bytes=$(python3 -c 'import os,sys; print(os.path.getsize(sys.argv[1]))' "$MODEL")
model_mib=$(( model_bytes / 1048576 + 1 ))
case "$RAM" in
    *[Gg]) ram_mib=$(( ${RAM%[Gg]} * 1024 )) ;;
    *[Mm]) ram_mib=${RAM%[Mm]} ;;
    *)     ram_mib=$(( RAM / 1048576 )) ;;
esac
if (( ram_mib < model_mib + 900 )); then
    echo "error: -m $RAM is too small for a ${model_mib} MiB model; use >= $(( (model_mib + 900 + 1023) / 1024 ))G" >&2
    exit 2
fi

exec python3 02-baremetal-os/usecase/baremetal_ai.py chat \
    --model "$MODEL" --ram "$RAM" --smp "$SMP" --accel "$ACCEL" "$@"
