# Fleet benchmark record

Measurements recorded on December 4, 2026. See [Fleet setup](FLEET_SETUP.md) for node setup.

## Qwen3-4B Q4_0: KVM vs. HVF

- Node A ran `83bb2ad` on an Intel Core i7-4771 at 3.50 GHz (4 cores / 8 threads) with 32 GB RAM and QEMU 11.1.2 on Linux.
- Node B ran `6f30971` on an Intel Core i5-10600 at 3.30 GHz (6 cores / 12 threads) with 64 GB RAM and QEMU 11.1.4 on macOS 26.7.1. The guest and benchmark harness sources matched `83bb2ad`.

The guest ELF is 26,716 bytes. Each run started a fresh 4-vCPU guest with 3 GiB RAM and a 2,048-token context. Every run prefilled 31 tokens and generated 64 tokens.

| Node / accelerator | Run | Guest boot (ms) | Boot to first token (s) | Prefill (tok/s) | Decode (tok/s) | Host wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / KVM | 1 | 85.49 | 3.55 | 9.00 | 8.01 | 13.15 |
| A / KVM | 2 | 89.96 | 3.75 | 8.53 | 8.27 | 13.10 |
| A / KVM | 3 | 86.20 | 3.59 | 8.89 | 8.13 | 13.08 |
| A / KVM | Median | 86.20 | 3.59 | 8.89 | 8.13 | 13.10 |
| B / HVF | 1 | 647.76 | 3.92 | 9.51 | 10.50 | 12.69 |
| B / HVF | 2 | 642.37 | 3.95 | 9.42 | 10.55 | 12.71 |
| B / HVF | 3 | 642.44 | 3.93 | 9.48 | 10.45 | 12.89 |
| B / HVF | Median | 642.44 | 3.93 | 9.48 | 10.50 | 12.71 |

Node B's median decode rate was **29% higher** than Node A's. B took 0.34 s longer to reach the first token and finished the run 0.39 s sooner. Guest boot and first-token timing come from the guest. Host wall time includes starting QEMU and loading the model. The comparison includes differences in CPUs, host operating systems, QEMU versions, and loader paths as well as the hypervisor.

### Reproduce the 4B runs

From the repository root, build the guest with `make os`. On B, the build used `make os OS_LD=x86_64-elf-ld OBJCOPY=x86_64-elf-objcopy` with GNU x86 ELF tools on `PATH`.

Use `models/qwen3-4b-q4_0.asmbin`. Its SHA-256 is `47c8e53c1ca29cafb67cb15e2b252ce5273617bd70866edfde73d78574b992c0`.

#### Split the model for the macOS loader

On B, QEMU 11.1.4 returned `Invalid argument` when reading the 2,273,286,336-byte model through a single generic-loader device. Load two raw pieces at consecutive guest addresses so the guest sees the same model at `0x10000000`. Skip this setup on A, which uses one loader device.

On B, set `QEMU_REAL` to the absolute path of an HVF-enabled `qemu-system-x86_64`. For an uninstalled QEMU source build, also set `QEMU_BIOS_DIR` to the absolute path of that source tree's `pc-bios` directory.

```sh
export QEMU_REAL="${QEMU_REAL:-$(command -v qemu-system-x86_64)}"
mkdir -p build/qwen3-4b-loader
split -b 1610612736 models/qwen3-4b-q4_0.asmbin build/qwen3-4b-loader/part-
cat build/qwen3-4b-loader/part-aa build/qwen3-4b-loader/part-ab | shasum -a 256
```

Check that the concatenated pieces match the model SHA-256 above, then install the wrapper in `build/`.

```sh
cat > build/qemu-hvf-split <<'PY'
#!/usr/bin/env python3
import os
from pathlib import Path
import sys

qemu = os.environ["QEMU_REAL"]
command = [qemu, "-nic", "none"]
if bios := os.environ.get("QEMU_BIOS_DIR"):
    command.extend(["-L", bios])
parts_dir = Path(__file__).resolve().parent / "qwen3-4b-loader"

for argument in sys.argv[1:]:
    image, separator, address = argument.rpartition(",addr=")
    if (
        separator
        and image.startswith("loader,file=")
        and image.endswith("/qwen3-4b-q4_0.asmbin")
    ):
        start = int(address, 0)
        for index, suffix in enumerate(("aa", "ab")):
            part = parts_dir / f"part-{suffix}"
            if index:
                command.append("-device")
            command.append(f"loader,file={part},addr={start},force-raw=on")
            start += part.stat().st_size
    else:
        command.append(argument)

os.execv(qemu, command)
PY
chmod +x build/qemu-hvf-split
export QEMU_BIN="$PWD/build/qemu-hvf-split"
```

#### Run the benchmark

Run the three passes sequentially while other inference is idle. The harness selects the generic loader automatically for this model size.

```sh
accel=kvm  # Set accel=hvf on B after exporting QEMU_BIN above.
for run in 1 2 3; do
  python3 02-baremetal-os/usecase/baremetal_ai.py ask --json \
    --accel "$accel" --model models/qwen3-4b-q4_0.asmbin --ram 3G \
    --smp 4 --ctx 2048 --max-tokens 64 \
    'List the numbers from 1 to 100 in increasing order, separated by commas.'
done
```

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

### Three-node bring-up smoke tests

On December 4, 2026, A's gateway listened on `127.0.0.1:18080`. It launched the local KVM guest on demand and proxied B (`100.119.227.1:8080`) and C (`100.113.17.10:8080`) over Tailscale. Both remote `llama-server` instances served Inkling on CPU with `--reasoning-effort none`. C also confirmed direct Tailscale reachability to A and B. A's OpenCode MCP integration is a separate local stdio path to a persistent QEMU guest.

| Gateway model ID | Verified from A |
| --- | --- |
| `A/baremetal-4b` | Local chat completion returned `4` for `2 + 2`. |
| `B/models/Inkling-2-Mini-UD-IQ4_XS.gguf` | Direct and proxied chat returned `OK`; the proxied stream ended with `[DONE]`. |
| `C/Inkling-2-Mini-UD-IQ2_XXS` | Proxied chat returned `OK`; the duel's Python prompt later returned valid Python with `finish_reason: stop`. |

The three-node sum-of-1-through-10 duel returned `55` twice. A and B agreed on the first run; C's script failed validation after one repair. After C restarted with `--reasoning-effort none`, A and C agreed on the rerun in 49.29 s (single shot: 12.20 s).

After quorum, the duel dropped its pending HTTP request to B. B's server log recorded cancellation of task 439 at `15:49:04.486 AEDT`, about half a second after quorum, and released its slot 1.69 seconds later. The slot held 144 tokens at release; that was the slot's token count, not a count of generated tokens or tokens saved.

These checks establish connectivity and observed server-side cancellation for this run. Comparable Inkling benchmarks on B and C and formal multi-node duel benchmarks are still pending.

### Off-LAN gateway smoke test

A fourth macOS machine on a separate internet connection joined the tailnet and reached A's gateway at `https://omarchy13.tail4500ba.ts.net/v1`. Tailscale Serve terminated HTTPS and proxied to A's loopback listener. `/v1/models` listed A, B, and C. Streamed chat returned `OK.` from A and `OK` from B and C, with `finish_reason: stop` and a final `[DONE]` for each. Access with Tailscale disconnected on that client has not been tested.
