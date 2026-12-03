# Attribution and notices

This repository is a focused extension of an existing open-source project. It
does not claim to have created the original engine or the underlying model.

## Original project

- **[`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm)** by Alexey
  Fateev (`alesha-pro`), MIT license.
- The shared x86-64 inference core, transformer loop, tokenizer, SMP boot code,
  and original Q8_0 path in this repository are derived from that project.
- The original five-phase project documentation and results remain at the
  upstream link; they are not duplicated here.

## Model

- **[Qwen3](https://github.com/QwenLM/Qwen3)** by Alibaba, Apache 2.0.
- Qwen3-4B weights are downloaded from Hugging Face with pinned revisions and
  SHA-256 verification. They are not committed to this repository.

## Methods and tools

- **[GGML / llama.cpp](https://github.com/ggml-org/llama.cpp)** for the Q4_0
  block and `q + 8` nibble convention and prior art for INT8 AVX2 matmul.
- **[NASM](https://www.nasm.us/)**, GNU binutils,
  **[QEMU](https://www.qemu.org/)** / KVM, **[Omarchy](https://omarchy.org/)** /
  Linux, Python, and NumPy.

## What this fork adds

The Q4_0 header flag and exporter, AVX2 INT4 x INT8 kernel and dequant path,
transformer stride integration, >2 GiB generic-loader support, validation,
tests, CI coverage, measurements, and documentation were built for this
repository. See [`docs/DEVLOG_Q4_0.md`](docs/DEVLOG_Q4_0.md).

No endorsement by the upstream authors or model providers is implied. The
original MIT copyright notice is retained in [`LICENSE`](LICENSE).
