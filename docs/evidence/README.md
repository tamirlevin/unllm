# Captured evidence

These files were captured on the project iMac (Omarchy Linux, i7-4771, 32 GB
RAM, KVM) while building and validating the Q4_0 path.

| File | Contents |
|---|---|
| `machine.txt` | OS, CPU, RAM, KVM, and tool versions |
| `qwen3-4b-baremetal.serial.txt` | Raw serial output from a successful 4B Q4_0 boot and 8-token generation |
| `qwen3-4b-baremetal.test.txt` | Assertions and summary for the same run |
| `math-fast-q8-1.txt` | Kernel unit tests for the default AVX2 INT4/INT8 build |
| `math-fast-q8-0.txt` | Kernel unit tests for the FP32-activation fallback |

Performance is memory-bandwidth-bound and varies with host load. The captured
run shows ~8.1 tok/s decode; other idle-host runs in the same session measured
up to ~8.9 tok/s. Correctness checks are deterministic: Q4_0 dequant is exact,
the independent Python reference has identical top-10 logits and greedy tokens,
and Phase 1 vs bare-metal text is byte-identical.
