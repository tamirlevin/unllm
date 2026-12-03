# Bare-metal Qwen3-4B Q4_0 OS

**Our result:** Qwen3-4B in 4-bit `Q4_0` boots a **26,716-byte** bare-metal
x86-64 kernel and answers at **8.1–9 tok/s** on 4 KVM vCPUs. The model is
2168 MiB; the VM has 3 GiB RAM and no guest operating system, libc, disk, or
network.

This is the part we built and verified on the project iMac. The original
upstream OS and Q8_0 engine are credited in [`NOTICE.md`](../NOTICE.md) and
described at [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm).

## Architecture

```mermaid
flowchart LR
    HF["Qwen3-4B BF16 shards"] -->|"export_weights.py --quant q4_0"| BIN[".asmbin Q4_0<br/>2168 MiB"]
    BIN -->|"QEMU generic loader<br/>addr 0x10000000"| RAM["Guest RAM<br/>3 GiB"]
    K["26 KB Multiboot kernel"] --> CORE["AVX2 INT4 x INT8 kernel<br/>+ FP16 block scales"]
    RAM --> CORE
    CORE --> KV["578 MiB KV arena<br/>outside model range"]
    CORE --> OUT["8-9 tok/s answers"]
```

The custom Q4_0 path is additive: the original Q8_0 loader and kernels remain
available and still pass their regression tests.

## Memory layout

```mermaid
flowchart TB
    A["0x00100000<br/>26 KB kernel"] --> B["0x10000000<br/>Q4_0 model start"]
    B --> C["0x977FA000<br/>model end (4 KiB aligned)<br/>2168 MiB"]
    C --> D["~648 MiB free region<br/>578 MiB KV arena + scratch"]
    D --> E["near 0xC0000000<br/>4 KiB Multiboot stub module"]
    E --> F["0xC0000000<br/>3 GiB RAM top"]
```

The kernel's `model_addr` / `model_size` override validates alignment, non-zero
size, overflow, and the upper RAM bound before `mem_init` excludes the model
range. This prevents the arena from ever overlapping weights.

## Build

```bash
make os
make os-check
```

`FAST_Q8=1` is the default. `FAST_Q8=0` builds the independent FP32-activation
reference path.

## Run

### One command (recommended)

```bash
QUANT=q4_0 scripts/ci_fetch_model.sh 4b   # once
bash scripts/chat-4b.sh                   # interactive chat
```

`scripts/chat-4b.sh` defaults to `--ram 3G --smp 4 --accel auto`, checks that
the model fits in guest RAM, and forwards extra arguments such as `--think`.

### Smoke test

```bash
make test-4b
# or:
python3 scripts/test_qemu_boot.py gen \
  --model models/qwen3-4b-q4_0.asmbin --expect-model Qwen3-4B \
  --ram 3G --smp 4 --accel kvm --loader
```

### Raw QEMU command

QEMU refuses `-initrd` files larger than 2 GiB, so we use a 4 KiB stub plus the
generic loader:

```bash
head -c 4096 models/qwen3-4b-q4_0.asmbin > /tmp/model_stub.bin
qemu-system-x86_64 -enable-kvm -cpu host -m 3G -smp 4 \
  -kernel build/asm-llm-os.elf -initrd /tmp/model_stub.bin \
  -device loader,file=$PWD/models/qwen3-4b-q4_0.asmbin,addr=0x10000000 \
  -append 'prompt="Hello" max_tokens=8 shutdown=1 model_addr=268435456 model_size=2273286336' \
  -nographic
```

Expected banner:

```text
Model : Qwen3-4B Q4_0 (2168 MiB @ 0x10000000, 36L, ctx=2048)
```

## Interactive console

At `asm-llm>`:

| Command | Action |
|---|---|
| `/think`, `/nothink` | Toggle Qwen3 reasoning mode |
| `/clear`, `/new`, `/reset` | Clear conversation history |
| `/bench` | Built-in latency/throughput benchmark |
| `/halt`, `/quit` | Clean ACPI poweroff |
| `/reboot` | Hard reset |
| `Ctrl-R` or serial BREAK | Reset even during generation |
| `/help` | Show commands |

### Kernel cmdline options

| Option | Default | Description |
|---|---:|---|
| `prompt="..."` | none | Batch prompt before the REPL |
| `max_tokens=N` | 128 | Tokens per prompt |
| `ctx=N` | 2048 | KV-cache context length |
| `threads=N` | 0 | Active SMP cores (`0` = all) |
| `think=0\|1` | 0 | Reasoning mode |
| `shutdown=0\|1` | 0 | Power off after batch prompt |
| `model_addr=N` | none | Decimal guest-physical model address (generic loader) |
| `model_size=N` | none | Decimal model size in bytes; end = addr + size |

## What we changed for Q4_0

- `HDR_FLAG_Q4_0 = 8` and `CTX_Q4_0` in the model context.
- Row stride `(K >> 1) + (K >> 4)` for embedding and every projection.
- Q4_0 dequant for embedding lookup.
- AVX2 INT4 x INT8 matmul: 4-block main loop + 2-block tail.
- FP32-activation fallback for `FAST_Q8=0`.
- `model_addr` / `model_size` loader override with validation.
- Q4-aware banner, Python reference, QEMU test tooling, and CI.

The complete format specification and debugging story are in
[`docs/Q4_0_PATH_B.md`](../docs/Q4_0_PATH_B.md) and
[`docs/DEVLOG_Q4_0.md`](../docs/DEVLOG_Q4_0.md).

## Verification

| Check | Result |
|---|---|
| Q4_0 matmul (`FAST_Q8=1`) | max abs error 1.907e-06 |
| Q4_0 matmul (`FAST_Q8=0`) | max abs error 3.815e-06 |
| Q4_0 dequant | 0.0 error |
| Python reference | top-10 identical, 2/2 greedy, cosine 0.999756 |
| Phase 1 vs bare metal | byte-identical 24-token answer |
| Q8_0 0.6B regression | ~31.7 tok/s decode, boot test passes |

Captured evidence: [`docs/evidence/`](../docs/evidence/).

## Troubleshooting

- **`Failed to open file ... .asmbin` with `-initrd`:** file is >2 GiB; use
  `--loader` / `scripts/chat-4b.sh`.
- **`!!!!!!!!` output:** historically an arena/model overlap caused by setting
  `mod_end = size` instead of `addr + size`; the current code validates and
  computes the end correctly.
- **Not enough RAM:** use `-m 3G` or more, or lower `ctx=1024`.
- **Slow with many vCPUs:** the kernel is memory-bandwidth-bound; use 4 cores.
