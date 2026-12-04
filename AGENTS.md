# AGENTS.md — Execution Runbook for `unllm` ("Old Hardware, New Life")

Welcome! This repository (`unllm`) is designed so **any coding agent or model** (including `console-openai/gpt-6.2-sol`, `opencode-go/beam-contributor`, `opencode/seaglass-alpha-free`, or `opencode/deepseek-v4.1-flash-free`) can pick up and execute one self-contained work unit at a time without losing context.

## 1. Read First
- **`docs/MASTER_PLAN.md`**: Complete 11-point code audit, hardware fleet strategy (2019 32GB Haswell iMac + 2020 64GB macOS iMac + 2021 16GB M1 Pro Omarchy M), ecosystem synthesis (`alesha-pro/llm.asm`, `pithings/unkernel`, `ashhart/Cortheon`, `ashhart/TensorFold`, `nace-ai/kapitsa`, `youssofal/MTPLX`, `Quorafind/inkling2-mlx`, `unsloth/Inkling-2-Mini-GGUF`), and the **Track A First** roadmap.
- **`docs/RUST_FOR_8088_VETERANS.md`**: Concise guide mapping every Rust construct used in this project to 8088 / x86-64 registers, memory layouts, and assembly equivalents.

## 2. Golden Rules for Every Agent Working in This Repo
1. **Work in Small, Verified Pieces:** Complete **one sub-milestone** (`A1.1`, `A1.2`, `A1.3`, `A2.1`, etc.) at a time, run its verification command, and commit before moving to the next.
2. **Never Break the Bare-Metal Baseline:** After any change to `shared/` or `02-baremetal-os/`, always verify:
   ```bash
   make all
   make test-math FAST_Q8=1 && python3 scripts/test_math.py build/test_math
   make test-math FAST_Q8=0 && python3 scripts/test_math.py build/test_math
   make all FAST_Q8=1
   ```
3. **Never Commit Model Weights or Build Artifacts:** `models/`, `build/`, `target/`, and `*.asmbin` are gitignored. (`models` is symlinked locally to `/home/tamir/Projects/llm.asm/models` on Machine A).
4. **Use `/advisor` or `/advisor-free` When Unsure:** In OpenCode, run `/advisor` (`console-openai/gpt-6.2-sol#high`), `/advisor-free` (`opencode/seaglass-alpha-free#high`), or `/advisor-argon` (`opencode-go/gemini-4-argon#high`) to audit diffs or architectural decisions.

---

## 3. Bite-Sized Execution Checklist (Track A First)

### Milestone A1: Baseline Assembly Fixes & Local Bare-Metal MCP Server (Machine A)

- [x] **Unit A1.1 — Fix `02-baremetal-os/kernel.asm` Stack Alignment & `max_tokens` Clamp:**
  - *Problem 1 (Audit #1):* `kernel_main` (`02-baremetal-os/kernel.asm:68-74`) enters with `rsp % 16 == 8` (from `call kernel_main` in `boot.asm:182`) and pushes 6 registers (48 bytes), leaving `rsp % 16 == 8` on every nested `call`. Add `sub rsp, 8` right after the 6 pushes in `kernel_main` (it never returns, so no matching `add rsp, 8` is needed).
  - *Problem 2 (Audit #9):* In `02-baremetal-os/kernel.asm` (`.chk_max_tok` around line 1313), clamp `rax` to `MAX_GEN_TOKENS` (`8192`) just like `01-qwen3-inference/main.asm:113-115` (`mov ecx, MAX_GEN_TOKENS; cmp rax, rcx; cmova rax, rcx`), and in `.decode_lp` (`kernel.asm:589-599`), check `cmp r13, [rbp + CTX_MAX_SEQ]; jae .decode_done` *before* writing `mov [rax + r15*4], r14d` into `CTX_BUF_GEN`.
  - *Verify:* `make all && python3 scripts/test_qemu_boot.py gen --model models/qwen3-0.6b-q8_0.asmbin --expect-model Qwen3-0.6B --accel kvm`

- [x] **Unit A1.2 — Fix `02-baremetal-os/runtime.asm` Underflow & `shared/tokenizer.asm` Byte-vs-Token Truncation:**
  - *Problem 1 (Audit #8):* In `02-baremetal-os/runtime.asm:185-197` (`.fallback_mem_upper`), ensure `rax > r8` (`cmp rax, r8; jbe .fb_above`) before `sub rcx, r8` so `rcx` cannot underflow when `r12 > r8` and `r9 <= r8`.
  - *Problem 2 (Audit #10):* In `shared/tokenizer.asm:35-38`, `tok_encode_bpe` clamps raw UTF-8 byte length `rsi` to `rcx` (`max_toks`), which truncates multi-byte UTF-8 prompts before BPE merging if `max_toks < byte_len`. Since `CTX_BUF_PROMPT` holds `MAX_PROMPT_TOKENS` (`8192`) `uint32` slots and initial step 1 writes 1 token per input byte into `out_toks`, keep the buffer-safety clamp `cmp rsi, rcx; jbe .len_ok; mov rsi, rcx` (because `out_toks` is used in-place for initial byte mapping!) and document that `max_toks` passed to `tok_encode_bpe` must be at least the raw byte length (up to `MAX_PROMPT_TOKENS = 8192`).
  - *Verify:* `make all && python3 02-baremetal-os/usecase/test_usecase.py`

- [x] **Unit A1.3 — Fix `scripts/export_weights.py` GGML Signed-Max `Q4_0` Scale & Untied `lm_head` Guard:**
  - *Problem 1 (Audit #5):* In `scripts/export_weights.py` (`quantize_matrix_q4_0_row_split`), replace `amax = np.max(np.abs(blocks), axis=2)` / `scale_f32 = amax / 8.0` with GGML's signed-max scale (or add `--q4-signed-scale` default on): find the element in each 32-weight block with maximum absolute value preserving its sign (`idx = np.argmax(np.abs(blocks), axis=2, keepdims=True); max_val = np.take_along_axis(blocks, idx, axis=2)[:, :, 0]`) and set `scale_f32 = np.where(max_val != 0.0, max_val / np.float32(-8.0), np.float32(0.0))` so the largest-magnitude weight maps to `-8` instead of clipping positive `+8` to `+7`.
  - *Problem 2 (Audit #10):* In `scripts/export_weights.py` (`export_model`), if `not tie_emb`, raise `SystemExit("Untied lm_head models require .asmbin HDR_OFF_LM_HEAD support (Track B)")` instead of silently omitting `lm_head.weight`.
  - *Verify:* `python3 scripts/test_math.py build/test_math`

- [x] **Unit A1.4 — Harden `02-baremetal-os/usecase/baremetal_ai.py` & Add `mcp_server.py`:**
  - *Problem (Audit #11):* In `BareMetalSession`, if a call times out in `_read_until`, set `self._dirty = True` and auto-restart or refuse reuse so stale tokens don't leak into the next turn.
  - Create `02-baremetal-os/usecase/mcp_server.py`: a zero-dependency Python JSON-RPC 2.0 stdio MCP server exposing `unllm_baremetal_ask`, `unllm_baremetal_triage`, `unllm_baremetal_status`, and `unllm_baremetal_reset` (guarded by a threading lock, defaulting to `models/qwen3-4b-q4_0.asmbin` with `3G` RAM or `models/qwen3-0.6b-q8_0.asmbin` with `2G` RAM).
  - Register the MCP server with OpenCode (`opencode mcp add unllm-baremetal ...`).

---

### Milestone A2: Tailscale 3-Machine Fleet Bring-Up

- [x] **Unit A2.1 — Fleet Discovery & Health Script (`scripts/fleet_doctor.py`):**
  - Checks local KVM + `build/asm-llm-os.elf`, checks Tailscale status (`tailscale status --json`), and probes configured fleet endpoints (Node A: 2019 iMac 32GB Bare-Metal / Linux, Node B: 2020 iMac 64GB macOS `hvf` / `llama-server` `Inkling-2-Mini`, Node C: 2021 M1 Pro 16GB Omarchy M Vulkan `llama-server`).
  - See [`docs/FLEET_SETUP.md`](docs/FLEET_SETUP.md) to bring the remote nodes online.

---

### Milestone A3: Rust `unllm` Gateway & `Cortheon-Lite` Execution-Verified Consensus (`crates/unllm-host`)

- [x] **Unit A3.1 — Scaffold `Cargo.toml` and `crates/unllm-host`:**
  - Build a clean standard Rust CLI (`unllm`) with subcommands:
    - `unllm fleet`: Prints live latency, model, and hardware table across the 3 machines.
    - `unllm duel --prompt "..."`: Runs **Single-Shot Vanilla** vs. **Cortheon-Lite Execution Consensus** ($B=2..4$ parallel code/PAL streams across the fleet, executed inside Linux `bwrap --unshare-all --ro-bind /usr /usr ...`, early-aborting remaining streams as soon as 2 scripts agree on the verified output, with 1-turn inline TIR traceback repair on error!).
    - `unllm serve --port 18080`: OpenAI `/v1/chat/completions` + `/v1/models` server so OpenCode and Omarchy's Agents panel (`~/.config/omarchy/agents/local.json`) can use `unllm` as a daily model provider.

---

### Milestone A4: The "Old Hardware, New Life" Benchmark Showcase

- [ ] **Unit A4.1 — Run & Record Fleet Benchmarks (`docs/FLEET_BENCHMARKS.md`):**
  - Local KVM, Node B HVF, local Inkling-2-Mini, and single-node duel measurements are recorded in [`docs/FLEET_BENCHMARKS.md`](docs/FLEET_BENCHMARKS.md), along with the three-node duel smoke tests. Comparable fleet-wide Inkling-2-Mini and duel benchmarks are pending.
  - Record reproducible side-by-side numbers for:
    1. 26 KB Bare-Metal Unikernel (`Qwen3-4B Q4_0`) on 2019 iMac (`KVM`) vs 2020 iMac (`HVF`).
    2. `Inkling-2-Mini` across the fleet.
    3. `unllm duel` (Single-Shot Vanilla vs Parallel Execution-Verified Consensus on math & coding challenges).
