# Bare-metal chat wrapper

`baremetal_ai.py` is the Python wrapper around the 26 KB bare-metal OS. This
fork extends it for **Qwen3-4B Q4_0**: it detects models larger than 2 GiB,
creates the 4 KiB Multiboot stub, adds the QEMU generic-loader device, and
passes `model_addr` / `model_size` to the kernel.

## Quick start

```bash
cd /path/to/llm.asm
QUANT=q4_0 scripts/ci_fetch_model.sh 4b
bash scripts/chat-4b.sh
```

Or use the wrapper directly:

```bash
export ASM_LLM_MODEL=models/qwen3-4b-q4_0.asmbin
export ASM_LLM_RAM=3G
export ASM_LLM_SMP=4

python3 02-baremetal-os/usecase/baremetal_ai.py ask "Explain CPU caches in 2 sentences."
python3 02-baremetal-os/usecase/baremetal_ai.py chat       # /halt to exit
python3 02-baremetal-os/usecase/baremetal_ai.py bench
```

## Triage logs or code

The serial console accepts 1,024 characters per line, so the wrapper splits
larger inputs across persistent KV-cache turns:

```bash
python3 02-baremetal-os/usecase/baremetal_ai.py triage --task log --file error.log
cat snippet.py | python3 02-baremetal-os/usecase/baremetal_ai.py triage --task code
```

## Tests

```bash
python3 -m unittest discover -s 02-baremetal-os/usecase -p 'test_usecase.py' -v
```

The suite has 14 tests (13 run by default, one opt-in slow test) covering the
kernel ELF/Multiboot header, one-shot inference, multi-turn memory and
`/clear`, triage chunking, SMP determinism, and CLI contracts. The Q4_0 path
also has model-free math tests and the `make test-4b` bare-metal smoke test.

See [`docs/Q4_0_PATH_B.md`](../../docs/Q4_0_PATH_B.md) for the full recipe and
[`NOTICE.md`](../../NOTICE.md) for upstream attribution.
