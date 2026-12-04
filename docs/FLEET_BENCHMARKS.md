# Fleet benchmark record

Local measurements from December 4, 2026, using `unllm` commit `83bb2ad`. Node A reported an Intel Core i7-4771 at 3.50 GHz (4 cores / 8 threads), 32 GB RAM, and QEMU 11.1.2. Nodes B and C were offline; follow [Fleet setup](FLEET_SETUP.md) before running their comparisons.

## Qwen3-4B Q4_0: KVM vs. HVF

The guest ELF is 26,716 bytes. Each run starts a new 4-vCPU guest with 3 GiB RAM and 2,048 context slots. The guest prefilled 31 tokens and generated 64 tokens in every run.

| Node / accelerator | Run | Guest boot (ms) | Boot to first token (s) | Prefill (tok/s) | Decode (tok/s) | Host wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / KVM | 1 | 85.49 | 3.55 | 9.00 | 8.01 | 13.15 |
| A / KVM | 2 | 89.96 | 3.75 | 8.53 | 8.27 | 13.10 |
| A / KVM | 3 | 86.20 | 3.59 | 8.89 | 8.13 | 13.08 |
| B / HVF | — | — | — | — | — | — |

Median on A: **8.13 generated tokens/s**. Boot and first-token timing come from the guest; host wall time also includes starting QEMU and loading the model.

```sh
make os
accel=kvm  # use hvf on B
for run in 1 2 3; do
  python3 02-baremetal-os/usecase/baremetal_ai.py ask --json \
    --accel "$accel" --model models/qwen3-4b-q4_0.asmbin --ram 3G \
    --smp 4 --ctx 2048 --max-tokens 64 \
    'List the numbers from 1 to 100 in increasing order, separated by commas.'
done
```

4B `.asmbin` SHA-256: `47c8e53c1ca29cafb67cb15e2b252ce5273617bd70866edfde73d78574b992c0`.

## Inkling-2-Mini

For a same-quant comparison, use the text-only `Inkling-2-Mini-UD-IQ2_XXS.gguf` on all three machines, then optionally measure `UD-IQ4_XS` on the 64 GB iMac separately. Record the quant, runtime build, backend and actual offloaded layers for each row. Run without a draft model or other inference traffic:

```sh
gpu_layers=0  # use -1 for full offload on C if it fits; record actual layers
llama-bench -m models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
  -ngl "$gpu_layers" -t 4 -p 128 -n 64 -r 3 -o json
```

| Node | Runtime / backend | Prefill pp128 (tok/s) | Decode tg64 (tok/s) |
| --- | --- | ---: | ---: |
| A | Unsloth llama.cpp build 12649 (`189f431bf`), Haswell CPU, 0 GPU layers | 13.59 ± 0.20 | 4.77 ± 0.24 |
| B | Pending | — | — |
| C | Pending | — | — |

Node A figures are mean ± sample standard deviation over three passes, with F16 K/V. The GGUF is 8,486,237,632 bytes; its SHA-256 is `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544`. A separate `llama-server` run also returned `OK` through the Rust gateway under the model ID `A/inkling-a`.

## Single-shot vs. sandboxed execution consensus

Both candidates ran locally on A with Qwen3-0.6B Q8_0. They received different prompts but used the same model and one shared launcher slot. Times are elapsed from each side's start, including model inference and any local queueing. This demonstrates the pipeline; multi-node performance and accuracy remain to be measured.

| Prompt | Expected | Single shot | Execution consensus |
| --- | ---: | --- | --- |
| Sum of 1 through 10 | 55 | Correct, 3.76 s | `55`, 11.71 s |
| Python even squares from `range(5)` | 20 | Correct, 6.85 s | `20`, 14.38 s |

Both single-shot replies included explanation despite the request for just an integer. Both pairs of sandboxed scripts agreed on the correct output. A separate HTTP fixture verified one-turn traceback repair and returning after two votes while a third endpoint was still pending; its timings are excluded.

```sh
cargo build --locked --release
export ASM_LLM_MODEL="$PWD/models/qwen3-0.6b-q8_0.asmbin" ASM_LLM_SMP=4
unset UNLLM_NODE_A_URL UNLLM_NODE_B_URL UNLLM_NODE_C_URL
target/release/unllm duel --branches 2 \
  --prompt 'What is the sum of the integers from 1 to 10 inclusive? Give only the integer.'
target/release/unllm duel --branches 2 \
  --prompt 'What does Python print for print(sum(x*x for x in range(5) if x % 2 == 0))? Give only the integer.'
```

0.6B `.asmbin` SHA-256: `14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796`.

Repeat with B and C online, `UNLLM_NODE_B_URL` and `UNLLM_NODE_C_URL` set, and `--branches 3` to include all three machines. Record the nodes and model IDs shown in the duel, compare answers against known outputs, and report disagreement as a separate outcome.
