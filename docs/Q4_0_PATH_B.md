# Qwen3-4B in 4-bit Q4_0 — bare-metal "Path B"

**One-line version:** a 4.02 B-parameter Qwen3 model quantized to 4 bits fits in
**2168 MiB** and runs in the 26 KB bare-metal OS at **8–9 tokens/s** on 4 CPU
cores, with no guest OS, libc, disk, or network.

This document is the complete, reproducible recipe for the Q4_0 path added to
`llm.asm`. The original Q8_0 path is unchanged and still works.

---

## 1. What changed

| Component | Change |
|---|---|
| `shared/constants.inc` | `HDR_FLAG_Q4_0 = 8`, context slot `CTX_Q4_0` |
| `shared/matmul.asm` | Q4_0 dequant + AVX2 INT4×INT8 matmul (4-block loop + tail); FP32-activation fallback for `FAST_Q8=0` |
| `shared/transformer.asm` | Reads the flag; row stride becomes `(K >> is_q4) + (K >> scale_shift)` for embedding and every projection |
| `scripts/export_weights.py` | `--quant q4_0` writer with GGML-style nibble packing |
| `02-baremetal-os/kernel.asm` | Banner prints `Q4_0`; `model_addr` / `model_size` cmdline options for models loaded outside `-initrd` |
| `scripts/test_qemu_boot.py` | `--loader` mode; banner accepts `Q[48]_0` |
| `02-baremetal-os/usecase/baremetal_ai.py` | Auto-detects models >2 GiB and uses the QEMU generic loader |
| `scripts/verify_ref.py` | Python reference understands Q4_0 rows |
| `scripts/chat-4b.sh` | One-command chat wrapper |

### On-disk format (`.asmbin v2`, flags `0xf`)

- Header flag `HDR_FLAG_Q4_0 = 8` (tied embeddings + QK-Norm + FP16 scales + Q4_0).
- A row of `K` weights is `[K/2 packed bytes][K/32 × 2-byte FP16 scales]`,
  so `row_stride = K/2 + K/16`.
- Each packed byte holds two weights: **low nibble = elements 0..15** of a
  32-weight block, **high nibble = elements 16..31**.
- Nibbles are stored as `q + 8` (0..15), GGML Q4_0 convention. The kernel
  reconstructs `q = nibble - 8` in `[-8, 7]`, with block scale `amax / 8` and
  `q = clip(round(w / scale), -8, 7)`.
- Activations are still Q8_0 (one INT8 quantization per matmul call), so the
  existing AVX2 `vpmaddubsw`/`vpmaddwd` throughput path is retained.

---

## 2. Requirements

- x86-64 CPU with **AVX2 + FMA + F16C**; Linux with KVM (`/dev/kvm`).
- `nasm`, GNU `binutils`, `qemu-system-x86_64`, Python 3 with `numpy`.
- `curl` and `sha256sum` (coreutils) for the pinned download + verification.
- About **20 GB free disk** while fetching/merging/exporting the BF16 checkpoint
  (the final `.asmbin` is 2.2 GB; the intermediate BF16 files can be deleted).
- Guest RAM: **`-m 3G`** (2168 MiB model + ~578 MiB KV arena at `ctx=2048`).

---

## 3. Build and obtain the model

```bash
cd llm.asm
make -j4 all os test-math

# Fetch pinned Qwen3-4B shards, verify SHA-256, merge, export as Q4_0:
QUANT=q4_0 scripts/ci_fetch_model.sh 4b
```

This produces `models/qwen3-4b-q4_0.asmbin`:

```
Total size   : 2,273,286,336 bytes (2167.97 MiB)
Format       : .asmbin v2 (quant=q4_0, scale_dtype=fp16, flags=0xf)
off_layers   : 228,761,792 (stride=56,792,064 x 36 layers)
```

Equivalent manual steps (useful if you already have the shards):

```bash
python3 scripts/merge_safetensors.py models/qwen3-4b-bf16/model.safetensors \
  models/qwen3-4b-bf16/model-0000{1,2,3}-of-00003.safetensors
python3 scripts/export_weights.py --model-dir models/qwen3-4b-bf16 \
  --out models/qwen3-4b-q4_0.asmbin --quant q4_0
rm -rf models/qwen3-4b-bf16        # optional: reclaim ~16 GB
```

> Model weights are **not** committed to this repository (`.gitignore` excludes
> `*.asmbin`, `*.safetensors`). They are fetched from Hugging Face with pinned
> revisions and verified hashes by the script above.

---

## 4. Run it

### Phase 1 — Linux, no QEMU

```bash
./build/asm-llm -m models/qwen3-4b-q4_0.asmbin -p "Hello" -n 16 -t 4
./build/asm-llm -m models/qwen3-4b-q4_0.asmbin --chat -t 4   # /quit to exit
```

### Phase 2 — bare metal (the science experiment)

**QEMU refuses `-initrd` files larger than 2 GiB.** The kernel therefore accepts
`model_addr` / `model_size` on the Multiboot cmdline: load the model directly
into guest RAM with the QEMU generic loader and pass a tiny stub module so
Multiboot module discovery still works. `test_qemu_boot.py` and
`baremetal_ai.py` do this automatically.

```bash
# One-shot smoke test
python3 scripts/test_qemu_boot.py gen \
  --model models/qwen3-4b-q4_0.asmbin --expect-model Qwen3-4B \
  --ram 3G --smp 4 --accel kvm --loader

# Interactive chat
bash scripts/chat-4b.sh
#   or:
python3 02-baremetal-os/usecase/baremetal_ai.py chat \
  --model models/qwen3-4b-q4_0.asmbin --ram 3G --smp 4 --accel kvm
```

Equivalent raw QEMU invocation:

```bash
head -c 4096 models/qwen3-4b-q4_0.asmbin > /tmp/model_stub.bin
qemu-system-x86_64 -enable-kvm -cpu host -m 3G -smp 4 \
  -kernel build/asm-llm-os.elf -initrd /tmp/model_stub.bin \
  -device loader,file=$PWD/models/qwen3-4b-q4_0.asmbin,addr=0x10000000 \
  -append 'prompt="Hello" max_tokens=8 shutdown=1 model_addr=268435456 model_size=2273286336' \
  -nographic
```

Expected banner:

```
Model : Qwen3-4B Q4_0 (2168 MiB @ 0x10000000, 36L, ctx=2048)
```

In the REPL: `/think`, `/nothink`, `/clear`, `/bench`, `/halt`.
Inside Phase 1 `--chat`: `/clear`, `/think`, `/nothink`, `/quit`.

---

## 5. Verified results (Intel i7-4771 @ 3.5 GHz, KVM, 4 vCPUs)

| Mode | Prefill | Decode |
|---|---:|---:|
| Phase 1 Linux (`-t 4`) | ~8.7 tok/s | ~7.3 tok/s |
| Bare-metal OS | ~9.5 tok/s | **8.1–8.9 tok/s** |

The original 0.6B Q8_0 path still yields ~31 tok/s decode in the same VM.

**Correctness checks**

- `python3 scripts/test_math.py build/test_math` — Q4_0 matmul (4-block AVX2
  loop **and** tail) and Q4 dequant are exact; `make test-math FAST_Q8=0`
  exercises the independent FP32-activation Q4 kernel.
- `scripts/verify_ref.py --model models/qwen3-4b-q4_0.asmbin --compare-asm ./build/asm-llm --max-tokens 2`:
  identical top-10 logits, 2/2 greedy tokens, cosine `0.999756` (differences
  only from FP32 accumulation order).
- Phase 1 and bare metal produced **byte-identical** text for a 24-token answer.
- `python3 scripts/test_qemu_boot.py gen --model models/qwen3-0.6b-q8_0.asmbin`
  (Q8_0 regression) passes.

**Quality context:** Published evaluations ([Qwen3 technical report,
arXiv:2505.09388](https://arxiv.org/abs/2505.09388), [Artificial Analysis
comparison](https://artificialanalysis.ai/models/comparisons/qwen3-4b-instruct-vs-gpt-4o-mini))
put Qwen3-4B (thinking on) roughly in **GPT-4o mini** territory on short tasks,
sometimes ahead on math/reasoning, but below GPT-4o / GPT-5-mini on broad
knowledge, long context, and agentic work. This build's context window is
2048 tokens, which is the largest practical gap. Note: the parity numbers above
show that the assembly matches the **Q4_0** reference exactly; they do *not*
measure Q4_0-vs-BF16 quality loss.

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `qemu-system-x86_64: Failed to open file '...asmbin'` with `-initrd` | File >2 GiB. Use `--loader` / `scripts/chat-4b.sh` (generic loader + stub). |
| Gibberish like `!!!!!!!!` after boot | Model/arena overlap. Ensure `model_size` is the **file size**, not `addr + size`; the kernel computes `mod_end = addr + size` itself. |
| `[FATAL] Not enough free physical RAM` | Use `-m 3G` or more, or reduce `ctx=1024`. |
| Slower decode with 8+ vCPUs | This is memory-bandwidth-bound; use `--smp 4`. |
| `python3` cannot find `numpy` | `python3 -m pip install numpy` (or your distro package). |

---

## 7. Files touched by the Q4_0 path

```
shared/constants.inc
shared/matmul.asm
shared/transformer.asm
scripts/export_weights.py
scripts/merge_safetensors.py
scripts/ci_fetch_model.sh
scripts/test_math.py
scripts/test_qemu_boot.py
scripts/verify_ref.py
scripts/chat-4b.sh
01-qwen3-inference/test_math.asm
02-baremetal-os/kernel.asm
02-baremetal-os/usecase/baremetal_ai.py
docs/Q4_0_PATH_B.md
```
