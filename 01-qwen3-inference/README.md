# Phase 1: Linux host runner for the Q4_0 experiment

`build/asm-llm` is the **15,960-byte** static Linux executable that runs the
same transformer and matmul core as the bare-metal OS. We keep it because it is
the fastest way to iterate and because it gives us an independent host-side
check on the bare-metal output.

The original upstream project used this binary for Qwen3-0.6B Q8_0. This fork
uses it for **Qwen3-4B Q4_0** and for exact Phase 1 vs bare-metal parity checks.
The upstream engine is credited in [`NOTICE.md`](../NOTICE.md); the original
project documentation is at
[`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm).

## Build

```bash
make inference test-math
```

## Run Qwen3-4B Q4_0

```bash
./build/asm-llm -m models/qwen3-4b-q4_0.asmbin -p "Hello" -n 16 -t 4
./build/asm-llm -m models/qwen3-4b-q4_0.asmbin --chat -t 4   # /quit to exit
```

Measured on the project iMac: ~7.3 tok/s decode with 4 threads. The bare-metal
OS is slightly faster (~8.1–8.9 tok/s) because it has less surrounding software.

## Why keep a Linux runner?

- **Fast iteration:** no QEMU boot cycle while changing kernels.
- **Parity oracle:** the 24-token CPU-cache answer is byte-identical between
  Phase 1 and the bare-metal OS.
- **Reference target:** `scripts/verify_ref.py --compare-asm ./build/asm-llm`
  compares the assembly logits against an independent Python Q4_0 decoder.

## Tests

```bash
make test-math FAST_Q8=1
python3 scripts/test_math.py build/test_math
make test-math FAST_Q8=0
python3 scripts/test_math.py build/test_math
```

The test driver in `01-qwen3-inference/test_math.asm` exercises Q4_0 matmul
(both the 4-block AVX2 loop and the tail), Q4_0 dequant, and the original Q8_0
paths.
