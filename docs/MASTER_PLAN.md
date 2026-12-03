# `unllm` Master Plan: Track A First ("Old Hardware, New Life" Demonstrable Fleet + Rust + Cortheon + Bare-Metal)

- **Date:** 2026-12-04 (Rev 5 — Re-ordered to **Track A First**: Stand up an immediately demonstrable, benchmarked 3-Machine Local AI Fleet over Tailscale with a **Rust Host / MCP / Cortheon-Lite Duel Engine** wrapping your existing **26 KB Bare-Metal Unikernel** + **`Inkling-2-Mini`** across your 2019 iMac, 2020 64 GB iMac, and M1 Pro Omarchy M laptop—*before* diving into deep Track B kernel surgery)
- **Current Repo:** `/home/tamir/Projects/llm.asm` (Commit `6cfc5d8`)
- **New Standalone Repo Target:** `tamirlevin/unllm` (cloned across all 3 machines via GitHub + connected via Tailscale)
- **The Demonstrable Story:** *"We turned three older Macs sitting on a desk (a 2019 Haswell iMac, a 2020 Intel iMac, and a 2021 M1 Pro laptop) into a self-hosted, execution-verified AI cluster over Tailscale—combining a 26 KB bare-metal assembly unikernel, Looped Transformers (`Inkling-2-Mini` / `Dory-4B`), and a Rust `Cortheon`-style consensus engine integrated straight into OpenCode and the Omarchy Agents panel."*

---

## Table of Contents

1. [Why "Track A First" Is the Smartest Engineering Move](#1-why-track-a-first-is-the-smartest-engineering-move)
2. [What the Track A Demonstrable Setup Looks Like (End-to-End Architecture)](#2-what-the-track-a-demonstrable-setup-looks-like-end-to-end-architecture)
3. [Where Rust Fits Right Now in Track A (Without Any Complex `#![no_std]` Kernel Surgery)](#3-where-rust-fits-right-now-in-track-a-without-any-complex-no_std-kernel-surgery)
4. [The 3-Day Track A Execution Blueprint (Milestones A1 – A4)](#4-the-3-day-track-a-execution-blueprint-milestones-a1--a4)
   - [Milestone A1: New Repo + `/advisor` + Local Bare-Metal MCP & OpenAI Server on Machine A](#milestone-a1-new-repo--advisor--local-bare-metal-mcp--openai-server-on-machine-a)
   - [Milestone A2: Tailscale 3-Machine Mesh (Machine A 32GB + Machine B 64GB + Machine C M1 Pro)](#milestone-a2-tailscale-3-machine-mesh-machine-a-32gb--machine-b-64gb--machine-c-m1-pro)
   - [Milestone A3: Rust Fleet Router & `unllm duel` (Cortheon-Lite Execution Consensus)](#milestone-a3-rust-fleet-router--unllm-duel-cortheon-lite-execution-consensus)
   - [Milestone A4: The Public Benchmark & Showdown ("Old Hardware, New Life")](#milestone-a4-the-public-benchmark--showdown-old-hardware-new-life)
5. [Track B (Phase 2 Backlog): Deep Bare-Metal Unikernel Upgrades (When/If We Want Them)](#5-track-b-phase-2-backlog-deep-bare-metal-unikernel-upgrades-whenif-we-want-them)
6. [Reference Appendix: All 11 Verified Code Audit Findings from `llm.asm`](#6-reference-appendix-all-11-verified-code-audit-findings-from-llmasm)

---

## 1. Why "Track A First" Is the Smartest Engineering Move

You nailed the key trade-off:
- **Track B** (rewriting the bare-metal kernel into a hybrid `#![no_std]` Rust + NASM batched/tree-verifying engine) is a multi-week low-level compiler and assembly project where you don't get to *see* or *use* the new system until thousands of lines of SIMD and ABI plumbing are done.
- **Track A First** gives you a **working, demonstrable, shareable system in hours—not weeks**, while **still showcasing your 26 KB bare-metal assembly OS (`build/asm-llm-os.elf`) AND giving you a great, gentle introduction to Rust!**

Here is why Track A First is actually **more** demonstrable for "Old Hardware, New Life":
1. **Your 26 KB Bare-Metal Unikernel (`02-baremetal-os`) Already Works Today!**
   - It *already* boots in `86.5 ms` and runs `Qwen3-4B Q4_0` at `8.9 tok/s` (and `Qwen3-0.6B Q8_0` at `31.7 tok/s`) on this 2019 iMac!
   - Even better: that *exact same* 26 KB `build/asm-llm-os.elf` binary can boot on your **2020 64 GB macOS iMac** via QEMU `--accel hvf` (`baremetal_ai.py` already supports `hvf`!) at ~14–16 tok/s!
2. **You Put All 3 Older Macs to Work Together Over Tailscale:**
   - **Machine A (2019 iMac, 32 GB, Omarchy Linux x86-64):** Runs the **26 KB Bare-Metal Assembly Unikernel** (`Qwen3-4B Q4_0` & `0.6B Q8_0`) under KVM + optional `Inkling-2-Mini` CPU benchmark.
   - **Machine B (2020 iMac, 64 GB, macOS x86-64):** Runs **both** the 26 KB Bare-Metal Unikernel under macOS `hvf` *and* **`Inkling-2-Mini` (`UD-IQ4_XS` 15.7 GB)** / `Qwen3.8-27B` with massive 64 GB context capacity.
   - **Machine C (2021 M1 Pro Laptop, 16 GB, Omarchy M `aarch64-apple`):** Runs native Apple Silicon Vulkan 1.4 / NEON **`Inkling-2-Mini` (`UD-IQ2_XXS` / `IQ3_XXS`)** or **`Qwen3.5-4B` / `Dory1.0-4B`** at high unified-memory speed (`40–60+ tok/s`), and acts as the low-power (`< 15W`) always-on node.
3. **You Learn & Use Rust Where Rust Is Easiest and Most Fun (The Host Gateway & `Cortheon-Lite` Duel CLI):**
   - Instead of fighting bare-metal `#![no_std]` linker scripts on Day 1, we write a clean, standard **Rust CLI & Server (`unllm`)** (just like `ashhart/Cortheon/rust` and `Quorafind/inkling2-mlx/launcher`).
   - It connects your 3 machines over **Tailscale**, plugs directly into **OpenCode (MCP + Custom Provider)** and the **Omarchy Agents Panel (`~/.config/omarchy/agents/local.json`)**, and runs **`unllm duel`** (racing single-shot Vanilla vs. parallel `Cortheon`-style execution-verified consensus across your old hardware fleet!).

---

## 2. What the Track A Demonstrable Setup Looks Like (End-to-End Architecture)

```mermaid
flowchart TB
    subgraph User["Your Daily Driver (OpenCode TUI + Omarchy Desktop + Web Cockpit)"]
        OC["OpenCode Agent<br/>- /advisor (OpenAI GPT-6.2 Sol #high)<br/>- MCP Tools: unllm_ask, unllm_triage, unllm_duel, unllm_fleet<br/>- Custom Local Model Provider (http://127.0.0.1:18080/v1)"]
        OMA["Omarchy Agents Panel (Super + Ctrl + X)<br/>Live Self-Hosted Token & Session Meter via local.json"]
    end

    subgraph RustGateway["unllm (Clean Standard Rust Binary — Runs on All 3 Machines over Tailscale)"]
        API["OpenAI /v1/chat/completions + MCP Server (stdio & HTTP/SSE)"]
        ROUTER["Tailscale Fleet Router & Health Monitor<br/>Auto-discovers & load-balances Nodes A, B, and C"]
        DUEL["Cortheon-Lite Execution Verifier (`unllm duel` / `unllm solve`)<br/>- Fires B=2..4 parallel code/math requests across the fleet<br/>- Executes scripts in Linux bwrap sandbox<br/>- Early-aborts remaining streams on >=2 agreement!<br/>- Inline TIR compiler/traceback self-repair"]
        API --> ROUTER
        API --> DUEL --> ROUTER
    end

    subgraph Tailnet["Your 3-Machine 'Old Hardware, New Life' Tailscale Fleet (112 GB Total RAM)"]
        NodeA["Node A: 2019 iMac (32 GB DDR3, Omarchy x86-64)<br/>- Tier 1: 26 KB Bare-Metal Assembly OS (KVM, Qwen3-4B Q4_0 @ 8.9 tok/s)<br/>- Tier 2: Phase 1 Linux 16 KB Assembly ELF (build/asm-llm)"]
        NodeB["Node B: 2020 iMac (64 GB DDR4, macOS x86-64)<br/>- Tier 1: 26 KB Bare-Metal Assembly OS (macOS HVF, Qwen3-4B Q4_0 @ ~15 tok/s)<br/>- Tier 2: llama-server Inkling-2-Mini (UD-IQ4_XS 15.7 GB, 64K ctx)"]
        NodeC["Node C: 2021 M1 Pro (16 GB Unified 200 GB/s, Omarchy M ARM64)<br/>- Tier 1: llama-server (Vulkan 1.4 / NEON) Inkling-2-Mini (UD-IQ2_XXS)<br/>- Tier 2: Fast 4B/9B Drafter & Low-Power Always-On Gateway"]
    end

    OC <--> API
    API -.-> OMA
    ROUTER <-->|"Tailscale / Local"| NodeA
    ROUTER <-->|"Tailscale"| NodeB
    ROUTER <-->|"Tailscale"| NodeC
```

---

## 3. Where Rust Fits Right Now in Track A (Gentle, Practical & High-Reward)

If you haven't written Rust before, **Track A is the single best way to learn it**:
- In Track A, we build **`unllm`**—a ~500-line standard Rust crate (`Cargo.toml` + `src/main.rs`) modeled directly on Ash Hart's `Cortheon/rust` (`cortheon-rs`) and `Quorafind/inkling2-mlx/launcher`.
- **Why you'll love this Rust code:**
  1. **One `cargo build --release` command** compiles a single, dependency-free native executable on your x86-64 Omarchy iMac, your ARM64 Omarchy M M1 Pro, and your macOS iMac.
  2. **It bridges old and new:** It spawns and talks to your **26 KB x86-64 assembly bare-metal OS** (`build/asm-llm-os.elf`) *and* your `llama-server` (`Inkling-2-Mini`) nodes over Tailscale.
  3. **It implements `unllm duel` (Cortheon-Lite in Rust):** Using Rust's `tokio::select!` / `FuturesUnordered`, it fans out 3 or 4 parallel prompts across your three machines simultaneously, runs the generated Python/C verification scripts inside a Linux `bwrap` sandbox, and **cancels the slower machines the instant two scripts agree on the answer!**
  4. We will include a **`docs/RUST_FOR_8088_VETERANS.md`** walkthrough in the repo explaining how every piece of that Rust program works under the hood.

---

## 4. The 4-Step Track A Execution Blueprint (Milestones A1 – A4)

Every milestone below produces a **visible, testable, demonstrable result** on its own:

### Milestone A1 (1–2 Hours, right here on the 2019 iMac):
**Create the New Repo + Apply the Safe Baseline Fixes + Launch Local Bare-Metal MCP in OpenCode**
1. Create the new standalone repository (`/home/tamir/Projects/unllm` + GitHub remote) so you can pull it on the M1 Pro and 2020 iMac anytime.
2. Copy in the proven 26 KB bare-metal OS (`02-baremetal-os`) and apply the **quick, zero-risk baseline bug fixes** we found in the audit:
   - `kernel.asm`: Add `sub rsp, 8` (16-byte stack alignment fix) + clamp `max_tokens` to `8192`.
   - `runtime.asm`: Guard `fallback_mem_upper` against underflow + reserve the 4 KiB Multiboot stub.
   - `export_weights.py`: Add GGML signed-max `Q4_0` scale (`scale = -signed_absmax / 8.0`).
   - `matmul.asm`: Optional 10-line unsigned-nibble `vpmaddubsw` optimization (verified by `test_math.py`).
3. Configure `~/.config/opencode/opencode.json` with **`/advisor`** (OpenAI `gpt-6.2-sol#high`) and **`/advisor-free`**, and register `"unllm"` in `~/.config/omarchy/agents/local.json`.
4. Stand up the **Local Bare-Metal Server & MCP Tool** on this iMac (`http://127.0.0.1:18080/v1` + OpenCode MCP tool `unllm_baremetal_ask` / `unllm_triage`) driving `build/asm-llm-os.elf` (`Qwen3-4B Q4_0`).
   - **Immediate Demo 1:** You call your 26 KB bare-metal assembly OS directly from OpenCode as an MCP tool and see the turn metered live in Omarchy's Agents panel (`Super + Ctrl + X`)!

---

### Milestone A2 (1–2 Hours, connecting the M1 Pro & 64 GB 2020 iMac):
**Tailscale 3-Machine Fleet Bring-Up (`Bare-Metal` + `Inkling-2-Mini`)**
1. Verify Tailscale connectivity between:
   - **Node A:** 2019 iMac (32 GB, Omarchy Linux x86-64) — serving the **26 KB Bare-Metal Assembly OS** (`Qwen3-4B Q4_0`).
   - **Node C:** 2021 M1 Pro (16 GB, Omarchy M `aarch64-apple`) — `git clone` the new repo; launch `llama-server` (Vulkan 1.4 / ARM64 NEON) with **`unsloth/Inkling-2-Mini-GGUF:UD-IQ2_XXS`** (or `Qwen3.5-4B` / `Dory1.0-4B`).
   - **Node B:** 2020 iMac (64 GB, macOS x86-64) — `git clone` the new repo; test **both** the 26 KB Bare-Metal Assembly OS under macOS `hvf` (`--accel hvf`) *and* `llama-server` with **`unsloth/Inkling-2-Mini-GGUF:UD-IQ4_XS` (`15.73 GB`)**.
2. **Immediate Demo 2:** From OpenCode on *any* of the three machines (or from your laptop on the couch), you can query any node on the tailnet (`baremetal-4b`, `m1pro-fast`, `imac64-inkling`).

---

### Milestone A3 (2–3 Hours):
**Build the Rust `unllm` Gateway & `Cortheon-Lite` Parallel Consensus Engine (`unllm duel`)**
1. Build the standalone Rust binary (`crates/unllm-host` -> `unllm`) with four subcommands:
   - `unllm fleet` — Pings all 3 machines over Tailscale, shows live hardware status, loaded models (`26 KB Bare-Metal OS` vs `Inkling-2-Mini`), RAM usage, and tok/s.
   - `unllm serve` — Unified OpenAI `/v1/chat/completions` + MCP server routing requests across the 3-machine fleet (with optional Cloudflare Tunnel ingress for access outside home).
   - `unllm solve <problem>` — Runs **Cortheon-Lite Execution-Verified Parallel Consensus**:
     - Dispatches $B=3$ or $B=4$ parallel candidate prompts across your fleet (e.g., Node A Bare-Metal + Node B 64GB + Node C M1 Pro racing simultaneously!).
     - Extracts generated Python/C verification scripts, runs them inside an isolated Linux `bwrap` sandbox (`0` network, `0` filesystem write access), and **early-aborts all slower streams the instant 2 scripts produce the same verified output!**
     - If a script fails with a syntax/runtime error or fails public sample I/O, runs 1 fast inline **TIR self-repair** turn with the compiler traceback.
   - `unllm duel` — Runs a live side-by-side terminal race (**Single-Shot Vanilla vs. Multi-Node `unllm` Execution Consensus**) on hard math/coding challenge prompts (like Ash Hart's `cortheon duel --preset ring`) with live streaming progress bars!

---

### Milestone A4 (1–2 Hours):
**The "Old Hardware, New Life" Showcase & Benchmark Report**
1. Run a reproducible benchmark suite across the 3-machine fleet:
   - **Test 1:** 26 KB Bare-Metal Unikernel (`Qwen3-4B Q4_0`) on 2019 iMac (`KVM`) vs. 2020 iMac (`HVF`).
   - **Test 2:** Looped Sparse MoE (`Inkling-2-Mini`) across 32 GB Haswell, 64 GB Comet Lake, and 16 GB M1 Pro Omarchy M.
   - **Test 3:** The `unllm duel` Showdown — proving that old hardware running parallel execution-verified consensus (`Cortheon-Lite`) solves hard reasoning and coding problems that defeat single-shot runs, with full telemetry logs and diagrams committed to the repo.

---

## 5. Track B (Phase 2 Backlog): Deep Bare-Metal Unikernel Upgrades (When/If We Want Them)

Because Track A keeps our 26 KB bare-metal OS as a first-class node in the fleet, we can cherry-pick Track B low-level kernel upgrades **one at a time whenever we feel like hacking assembly/Rust**, and immediately see their speedup inside `unllm fleet` and `unllm duel`:
- **B1:** `FP16` KV-Cache (`F16C`) + GQA 4-Query-Head Grouping in `transformer.asm` (halves bare-metal KV RAM to `288 MiB`, 4x less KV traffic).
- **B2:** `COM2 (0x2F8)` Framed Binary Token RPC + $O(1)$ (`0.00 ms`) KV-Prefix Rewind (eliminating the 1024-byte UART text bottleneck).
- **B3:** 4-Row Batched Forward Pass (`matmul_q4_0_batch4`) + Confidence-Gated Speculation + `KFlash` Best-First Candidate Trees.
- **B4:** 64 GiB Huge-Page Paging (`boot.asm`) + `#![no_std]` Rust Control Plane + Native 2-Loop `Nemotron Dory1.0 4B` & `LoopCD-Hidden` in bare metal.

---

## 6. Reference Appendix: All 11 Verified Code Audit Findings from `llm.asm`

*(Preserved from Round 1 & Round 2 Audits so no technical detail is ever lost)*

1. **SysV 16-Byte Stack Alignment Bug (`02-baremetal-os/kernel.asm:68-75`):** `kernel_main` enters with `rsp % 16 == 8` and pushes 6 registers (48 bytes) without `sub rsp, 8`, leaving the stack misaligned by 8 bytes on nested calls.
2. **Dead Arena Allocations (`CTX_BUF_XQ`, `CTX_BUF_XS`) vs Static `.bss` `Q8_MAX_K = 16384` (`shared/transformer.asm:264-273` vs `shared/matmul.asm:193-265`):** `matmul.asm` uses static `.bss` buffers (`16384` cap, exceeded by 14B/32B) instead of the arena pointers, and `transformer.asm` omits `dim` from the max-K calculation.
3. **Token-at-a-Time (`GEMV`) Prefill (`kernel.asm:543-556`, `main.asm:584-596`):** Streams ~1.90 GiB of layer weights per prompt token.
4. **Three-Place 4 GiB Guest RAM Clamp (`boot.asm:89-122`, `runtime.asm:108-119`, `kernel.asm:158-180`):** Plus `HDR_MAX_SEQ_LEN = 4096` in the exported 4B `.asmbin`.
5. **GGML Signed-Max `Q4_0` Scale (`scripts/export_weights.py:135-139`):** Using `scale = -signed_absmax / 8.0` eliminates `+8 -> +7` (`12.5%`) positive outlier clipping with zero assembly changes.
6. **Unsigned-Nibble `vpmaddubsw` Fast Path (`shared/matmul.asm:548-563`):** Passing unsigned nibbles `n = q + 8` (`0..15`) and signed `xq` (`-127..127`) directly to `vpmaddubsw` and subtracting `8 * sum(xq_block)` removes `vpsubb`, `vpabsb`, and `vpsignb` (6 instructions saved per 4 blocks).
7. **GQA 4-Head Grouping (`shared/transformer.asm:890-982`) & `FP16` KV-Cache:** Grouping the 4 Q heads sharing each KV head cuts KV loads by 4x; `FP16` KV halves cache RAM (`576 MiB -> 288 MiB`).
8. **`runtime.asm:173-207` `fallback_mem_upper` Underflow & Stub Reservation:** Guard against `min_floor > mem_upper_end` and reserve both the generic-loader model range and the 4 KiB Multiboot stub module.
9. **Unclamped `opt_max_tok` in `kernel.asm:589-599, 1313-1322`:** Clamp `max_tokens` to `MAX_GEN_TOKENS` (`8192`) and check `r13 >= CTX_MAX_SEQ` before writing to `CTX_BUF_GEN`.
10. **`tokenizer.asm:35-38` Pre-Merge Byte Truncation & Untied `lm_head` Validation (`export_weights.py`):** Stop truncating raw input byte length against token capacity before BPE merges; reject untied exports until `HDR_OFF_LM_HEAD` (offset `112`) is supported.
11. **`baremetal_ai.py:342-368` Prompt Marker Spoofing & Timeout Desync:** Use unique per-turn markers (so generated text containing `asm-llm>` cannot terminate `_read_until` early) and mark timed-out sessions dirty for automatic restart.
