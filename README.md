<div align="center">

# `unllm` — Old Hardware, New Life

**A 26 KB bare-metal x86-64 assembly unikernel + Looped Transformers + a Rust `Cortheon`-style execution-verified consensus engine across a 3-machine Tailscale fleet.**

[`Master Plan & 11-Point Audit`](docs/MASTER_PLAN.md) · [`Agent Execution Runbook`](AGENTS.md) · [`Rust for 8088 Veterans`](docs/RUST_FOR_8088_VETERANS.md) · [`Q4_0 Bare-Metal Spec`](docs/Q4_0_PATH_B.md)

</div>

---

## What This Project Is

Starting from our verified **26,716-byte bare-metal `Qwen3-4B Q4_0` OS** (`llm.asm` Path B, running at `8.1–8.9 tok/s` with zero guest OS, zero libc, zero disk, and zero network), **`unllm`** expands the experiment into a two-track systems & local-AI showcase:

1. **Track A (Immediate 3-Machine Tailscale Fleet + Rust `Cortheon-Lite` Consensus):**
   - Connects three older Macs over **Tailscale**:
     - **Node A (2019 Intel iMac, 32 GB DDR3, Omarchy Linux x86-64):** Runs the **26 KB Bare-Metal Assembly Unikernel** (`Qwen3-4B Q4_0` & `0.6B Q8_0`) under KVM.
     - **Node B (2020 Intel iMac, 64 GB DDR4, macOS):** Runs both the **26 KB Bare-Metal Assembly Unikernel** under macOS `hvf` (`~15 tok/s`) and **`Inkling-2-Mini` (`UD-IQ4_XS` 15.7 GB, 26B/5.4B-active Looped Sparse MoE)**.
     - **Node C (2021 M1 Pro Laptop, 16 GB Unified 200 GB/s, Omarchy M `aarch64-apple`):** Runs native Aurora Silicon + Vulkan 1.4 / NEON **`Inkling-2-Mini`** and fast 4B/9B models (`40–60+ tok/s`).
   - Unites them behind a **Rust Host Gateway, MCP Server & `Cortheon-Lite` Duel Engine (`unllm`)** that races parallel executable scripts inside a Linux `bwrap` sandbox and early-aborts slower nodes the instant $\ge 2$ verified scripts agree—plugged directly into **OpenCode** and the **Omarchy Agents Panel (`Super + Ctrl + X`)**.

2. **Track B (Next-Gen Bare-Metal Unikernel Upgrades):**
   - Modular low-level upgrades to the bare-metal engine inspired by the 2026 ecosystem (`ashhart/TensorFold`, `ashhart/Cortheon`, `nace-ai/kapitsa` `KFlash`, `youssofal/MTPLX`, `Quorafind/inkling2-mlx`, `alesha-pro/Looped-Qwen3.8`, and `pithings/unkernel`):
     - Unsigned-nibble `vpmaddubsw` `Q4_0` inner loop & GGML signed-max `Q4_0` quantization.
     - `FP16` KV-Cache (`F16C`) + GQA 4-query-head grouping.
     - `COM2 (0x2F8)` framed binary token RPC + $O(1)$ (`0.00 ms`) KV-prefix rewind.
     - 4-row batched forward pass (`matmul_q4_0_batch4`), Confidence-Gated Speculation, `KFlash` best-first candidate trees, and native 2-loop `Nemotron Dory1.0 4B` / `Looped-Qwen` recurrence.

---

## Quick Start for Agents & Developers

1. Read **[`AGENTS.md`](AGENTS.md)** for the bite-sized execution checklist (`Milestone A1` $\rightarrow$ `A4`).
2. Read **[`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md)** for the complete 11-point code audit and architectural diagrams.
3. Read **[`docs/RUST_FOR_8088_VETERANS.md`](docs/RUST_FOR_8088_VETERANS.md)** for the assembly-to-Rust mapping guide.
4. See **[`docs/FLEET_SETUP.md`](docs/FLEET_SETUP.md)** to bring the other machines online and run the gateway.
