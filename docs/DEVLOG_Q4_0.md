# Devlog: building Qwen3-4B Q4_0 on this iMac

**Dates:** 2026-11-30 → 2026-12-01  
**Machine:** Omarchy Linux iMac, i7-4771 @ 3.5 GHz, 32 GB RAM, KVM  
**Starting point:** the upstream `alesha-pro/llm.asm` tree, which ran Qwen3-0.6B
Q8_0 in a 25 KB-class bare-metal OS but had no 4-bit path.

The goal was the "Path B" experiment: fit Qwen3-4B into a 3 GiB bare-metal VM
and recover decode speed with 4-bit weights. This is the record of what was
actually built, debugged, and measured here — not a claim that the upstream
engine or model was created here.

---

## 1. Format and kernel work

We added `.asmbin` flag `HDR_FLAG_Q4_0 = 8` and a row layout of
`[K/2 packed nibbles][K/32 × fp16 scales]`, with stride `(K >> 1) + (K >> 4)`.
The block scale is `amax / 8`; quantized values are clipped to `[-8, 7]`.

`shared/matmul.asm` gained:

- a 4-block (128-weight) AVX2 loop plus a 2-block tail;
- a Q4_0 dequant path for embedding lookup;
- an FP32-activation fallback for `FAST_Q8=0` builds.

`shared/transformer.asm` learned the flag and the new stride for every matrix,
including the tied LM head. The original Q8_0 branch was left intact.

## 2. The first math test failed — nibble convention bug

The first Q4_0 matmul test produced plausible-looking but completely wrong
numbers. A register-level debug session showed the kernel decoded packed byte
`0x21` as `-7`, while the Python reference expected `+1`.

The cause: the kernel correctly implements the GGML convention
`q = nibble - 8`, but the Python packer stored `q & 0x0F` instead of
`(q + 8) & 0x0F`. Those are different for negative values.

After fixing the packer, the unit test matched to `9.537e-07`.

## 3. Coverage beyond the happy path

The initial test used `K=64`, which only exercised the Q4_0 tail loop. We
extended it to `K=192` so it runs one full 4-block AVX2 iteration and then the
2-block tail. We also added a dequant test (embedding lookup), which is exact
(`0.0` error), and verified both `FAST_Q8=1` and `FAST_Q8=0` builds.

## 4. Exporting and running 4B in Phase 1

The pinned three-shard BF16 checkpoint was downloaded, SHA-256 verified, and
merged. The Q4_0 export took ~44 seconds and produced:

```text
Total size   : 2,273,286,336 bytes (2167.97 MiB)
Format       : .asmbin v2 (quant=q4_0, scale_dtype=fp16, flags=0xf)
off_layers   : 228,761,792 (stride=56,792,064 x 36)
```

Phase 1 immediately produced coherent answers at ~7.3 tok/s decode with 4
threads.

## 5. QEMU's 2 GiB initrd limit and the loader path

Bare-metal boot initially failed before our code ran:

```text
qemu-system-x86_64: Failed to open file '.../qwen3-4b-q4_0.asmbin'
```

QEMU refuses `-initrd` files above 2 GiB. We added `model_addr` / `model_size`
cmdline options and loaded the model with:

```text
-device loader,file=.../qwen3-4b-q4_0.asmbin,addr=0x10000000
```

A 4 KiB stub still supplies Multiboot module discovery; the kernel then points
at the generic-loader copy.

The first loader run printed `!!!!!!!!`. Debugging found an off-by-base error:
we set `mod_end = size` instead of `mod_end = addr + size`, so the allocator
believed ~256 MiB at the end of the model were free and the KV arena overlapped
weights. After the fix, the banner showed `2168 MiB @ 0x10000000` and the answer
was coherent.

## 6. Results

| Run | Prefill | Decode |
|---|---:|---:|
| Phase 1 Linux, 4 threads | ~8.7 tok/s | ~7.3 tok/s |
| Bare-metal KVM, 4 vCPUs | ~9.5 tok/s | **8.1–8.9 tok/s** |

Representative bare-metal run:

```text
Model : Qwen3-4B Q4_0 (2168 MiB @ 0x10000000, 36L, ctx=2048)
Prompt: Hello
Hello! How can I assist you today
[asm-llm-os] prefill: 13 tok in 1370.11 ms (9.49 tok/s)
[asm-llm-os] decode : 8 tok in 790.45 ms (8.86 tok/s, cores=4) ctx=23/2048
```

Correctness checks:

- Q4_0 math tests pass in both `FAST_Q8` modes; dequant is exact.
- Independent Python Q4 reference: identical top-10 logits, 2/2 greedy tokens,
  cosine `0.999756` (FP32 accumulation-order differences only).
- Phase 1 and bare metal produced byte-identical text for a 24-token answer.
- Q8_0 0.6B regression still passes (~31.7 tok/s decode).
- Full use-case suite: 13 passed, 1 intentionally skipped.

## 7. Publish hardening

A second-opinion review before making the repo public found and we fixed:

- stale clone URL, binary sizes, and upstream flags;
- a machine-specific path and a hint to an unpublished macOS shim;
- missing CI coverage for Q4_0 math;
- missing validation on `model_addr` / `model_size`;
- missing RAM guards in the chat/test wrappers;
- stale Q8_0 labels and an overreaching quality claim.

The kernel now rejects a missing size, non-4 KiB-aligned address, overflow, or
an end address at/above `0xF0000000`. A bad cmdline prints a clear `[FATAL]`
instead of silently corrupting model memory.

## 8. What we learned

- **Nibble conventions are not cosmetic.** `q & 0x0F` and `q + 8` are different
  encodings; mixing them produces silent garbage.
- **The 2 GiB initrd limit is a QEMU/loader constraint**, not a guest memory
  limit. A generic loader + cmdline descriptor is enough for this 32-bit
  Multiboot design.
- **Memory layout bugs look like model-quality bugs.** `!!!!!!!!` was a heap
  overlap, not a bad checkpoint.
- **Q4_0 is memory-bandwidth-bound.** Four vCPUs are the sweet spot on this iMac;
  more cores did not help.

## Evidence and credits

See [`Q4_0_PATH_B.md`](Q4_0_PATH_B.md) for the complete recipe and
[`../docs/evidence/`](evidence/) for captured machine info, serial output, and
math-test logs.

This work extends [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm)
(MIT, Alexey Fateev), uses Alibaba's Qwen3 models (Apache 2.0), follows the
GGML/llama.cpp Q4_0 convention, and was built with NASM, GNU binutils,
QEMU/KVM, Omarchy/Linux, Python, and NumPy. The original README is preserved
at the [`alesha-pro/llm.asm` upstream repository](https://github.com/alesha-pro/llm.asm).
