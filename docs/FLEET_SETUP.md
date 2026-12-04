# Bring the other two machines online

The 2019 Intel iMac is Node A. The 2020 Intel macOS iMac is Node B; the 2021 M1 Pro running native Omarchy M is Node C. B and C were offline during development, so the commands below also serve as their first verification.

## On Nodes B and C

1. Install Git, GitHub CLI, and Tailscale using the native installer or package manager on each machine. Sign in to the same tailnet as Node A. Confirm the three machines appear in Tailscale and record the IP or MagicDNS name of each:

   ```sh
   tailscale status
   tailscale ip -4
   ```

   If the macOS Tailscale app is installed without a CLI on `PATH`, use the addresses shown in the app.

2. Authenticate to GitHub with an account that has access to the private repo, then clone it:

   ```sh
   gh auth login
   gh repo clone tamirlevin/unllm
   cd unllm
   ```

   Models are kept outside Git. Copy the `.asmbin` files privately from Node A for x86 guest testing, and download GGUF files separately for native inference. Put them in `models/` or link that directory to your local model store.

3. Install a native `llama-server` build that supports Inkling-2-Mini. Unsloth's [Inkling guide](https://unsloth.ai/docs/models/inkling-2-mini) recommends [b12649-mix-c7059d6](https://github.com/unslothai/llama.cpp/releases/tag/b12649-mix-c7059d6); use the macOS x64 archive on B and choose the native ARM64 archive matching `uname -s` on C. Keep `llama-server` and its bundled libraries together on extraction. Start with CPU inference on B. On the M1 Pro, confirm the actual backend in `llama-server --list-devices` and the startup log before recording accelerated results.

   Download the [text model GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (the projector and draft model are optional). With the Hugging Face CLI installed, run the following on B and use `UD-IQ2_XXS` instead on C:

   ```sh
   quant=UD-IQ4_XS
   hf download unsloth/Inkling-2-Mini-GGUF "Inkling-2-Mini-$quant.gguf" --local-dir models
   ```

   On each machine, substitute its own Tailscale IP and use the same `quant` as above. Start with a modest context size; raise it after confirming the model loads without excessive memory pressure.

   ```sh
   llama-server --host REPLACE_WITH_TAILNET_IPV4 --port 8080 \
     --model "models/Inkling-2-Mini-$quant.gguf" --ctx-size 4096 \
      --reasoning-effort none
   ```

   Add `--gpu-layers 0` on B for the CPU smoke test. Keep this listener on the tailnet IP and restrict who can reach port 8080 using your tailnet policy. `--reasoning-effort none` passed on B and C; `--reasoning-budget 0` produced repeated control tokens on B. From Node A, verify both `/v1/models` and a small completion:

   ```sh
   url=http://REPLACE_WITH_TAILNET_NAME:8080/v1
   curl --fail-with-body "$url/models"
   curl --fail-with-body "$url/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{"model":"REPLACE_WITH_ID_FROM_MODELS","messages":[{"role":"user","content":"Reply with only OK."}],"max_tokens":64}'
   ```

## Optional x86 guest on the 2020 Intel iMac

Install QEMU, NASM, Python 3, LLVM (including `ld.lld` and `llvm-objcopy`), and GNU Make. On macOS, build the guest with `make os`; the `make all` host binaries target Linux. If building the guest locally is inconvenient, copy `build/asm-llm-os.elf` from Node A at the same revision.

```sh
make os
sysctl -n kern.hv_support
python3 scripts/test_qemu_boot.py gen --accel hvf \
  --model models/qwen3-0.6b-q8_0.asmbin --expect-model Qwen3-0.6B
```

For the 4B guest, the model is too large for QEMU `-initrd`; try the harness's generic loader:

```sh
python3 scripts/test_qemu_boot.py gen --accel hvf --loader --ram 3G \
  --model models/qwen3-4b-q4_0.asmbin --expect-model Qwen3-4B
```

If the macOS QEMU build cannot load it as one file, set up `QEMU_BIN` with [Node B's split-loader wrapper](FLEET_BENCHMARKS.md#split-the-model-for-the-macos-loader) and rerun the smoke test.

## Check the fleet from Node A

Install and sign in to Tailscale on Node A as well. Set these URLs in the terminal that will run the checks and gateway. B and C can use MagicDNS names or Tailscale IPs.

```sh
export UNLLM_NODE_B_URL=http://REPLACE_WITH_INTEL_IMAC:8080/v1
export UNLLM_NODE_C_URL=http://REPLACE_WITH_M1_PRO:8080/v1
python3 scripts/fleet_doctor.py
```

Set `UNLLM_NODE_A_URL` too if running a separate OpenAI-compatible server on A. Leave it unset when testing the bare-metal VM directly. The doctor reports the local KVM and kernel separately; `--require-all` requires all three HTTP endpoints, local KVM and an active Tailscale connection. `--json` emits the same health information for scripts.

## Run the gateway on Node A

Install stable Rust with Cargo. Build from the repository root:

```sh
cargo build --locked --release
make os
target/release/unllm fleet
target/release/unllm serve --port 18080
```

With `UNLLM_NODE_A_URL` unset, the gateway uses the locally built x86 guest and prefers the 4B model when its `.asmbin` is present. `ASM_LLM_MODEL`, `ASM_LLM_RAM`, and `ASM_LLM_SMP` can override the local setup. The gateway binds `127.0.0.1`; it can route to either configured tailnet server from there.

Use `curl http://127.0.0.1:18080/v1/models` to see IDs such as `A/baremetal-4b` and `B/<upstream-model-id>`. Configure a custom OpenCode provider by adding the following to the existing `opencode.json` and listing the exact IDs returned for your machines:

```json
{
  "providers": {
    "unllm": {
      "name": "unllm fleet",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:18080/v1" },
      "models": {
        "B/REPLACE_WITH_ID_FROM_LLAMA_SERVER": { "name": "2020 iMac" }
      }
    }
  }
}
```

The local bare-metal HTTP model accepts text-only chat with a 1,000-byte assembled prompt and returns its streamed response after generation finishes. For interactive work in OpenCode, the project also registers the bare-metal MCP tools; use an HTTP node for OpenAI tool-calling features supported by that node.

To compare plain inference with sandboxed Python execution on Node A, install `bubblewrap`, `python3`, and `prlimit` (usually in `util-linux`). Run:

```sh
target/release/unllm duel --branches 3 \
  --prompt 'What is the sum of the squares from 1 to 50 inclusive?'
```

The duel rotates candidates over available nodes. With a single endpoint it repeats that endpoint, so agreement can reflect a shared model error. Compare the two printed results against a known answer when benchmarking.
