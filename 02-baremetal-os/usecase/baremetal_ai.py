#!/usr/bin/env python3
"""
Bare-Metal Micro-VM AI Assistant & Triage CLI (`02-baremetal-os` use case).

Runs Qwen3-0.6B inside an ephemeral, zero-OS, 25 KB bare-metal x86-64 kernel
(no Linux/macOS guest OS, no libc, no disk, no network) under QEMU HVF/KVM.

Modes:
  ask    : One-shot question in an ephemeral bare-metal micro-VM
  triage : Analyze logs, code, or text from --file / stdin (auto-chunks across
           persistent KV-cache turns if input exceeds the 1024 B line buffer)
  chat   : Launch an interactive bare-metal serial console (`asm-llm>`)
  bench  : Measure cold boot, prefill/decode tok/s, and 1-vs-N core determinism
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

BANNER_MODEL_RE = re.compile(
    r"Model\s*:\s*(Qwen3-[0-9.]+B)\s+(Q[48]_0)\s+\((\d+)\s+MiB\s+@\s+(0x[0-9a-fA-F]+),\s*(\d+)L,\s*ctx=(\d+)\)"
)
SMP_RE = re.compile(r"SMP\s*:\s*(\d+)/(\d+)\s+x86-64 cores online")
BOOT_LINE_RE = re.compile(r"RAM\s*:\s*(\d+)\s+MiB\s*\|\s*Arena:\s*(\d+)\s+MiB\s*\|\s*Boot:\s*([0-9.]+)\s*ms")
PREFILL_RE = re.compile(r"\[asm-llm-os\] prefill:\s*(\d+)\s+tok in\s+([0-9.]+)\s+ms\s*\(([0-9.]+)\s+tok/s\)")
DECODE_RE = re.compile(
    r"\[asm-llm-os\] decode\s*:\s*(\d+)\s+tok in\s+([0-9.]+)\s+ms\s*\(([0-9.]+)\s+tok/s,\s*cores=(\d+)\)(?:\s*ctx=(\d+)/(\d+))?"
)
BOOT_TTFT_RE = re.compile(
    r"\[asm-llm-os\] boot\s*:\s*ready\s+([0-9.]+)\s+ms\s*\|\s*boot->1st-tok\s+([0-9.]+)\s+ms"
)
CTX_RESET_RE = re.compile(r"\[chat\] context full")

# Framed REPL output escapes 0x1d and 0x1e as 0x1d followed by the byte XOR 0x40.
SERIAL_FRAME_END = b"\x1e"

MAP_SUMMARY_PROMPT = (
    "Summarize the key facts from the context above in 2-3 concise sentences. "
    "Preserve exact names, numbers, and marker values verbatim."
)
REDUCE_SUMMARY_PROMPT = (
    "Combine the key facts from the summaries above into 3 concise sentences. "
    "Preserve exact names, numbers, and marker values verbatim."
)

TASK_PROMPTS = {
    "log": "Identify the root cause of the error in the logs above and suggest one concrete fix in 2-3 concise sentences.",
    "code": "Explain what the code above does and flag any bugs or edge cases in 2-3 concise sentences.",
    "summarize": "Summarize the key points from the text above in 3 concise bullet points.",
}


@dataclasses.dataclass
class TurnResult:
    reply: str
    prefill_tok: int = 0
    prefill_ms: float = 0.0
    prefill_tps: float = 0.0
    decode_tok: int = 0
    decode_ms: float = 0.0
    decode_tps: float = 0.0
    cores: int = 0
    ctx_used: int = 0
    ctx_max: int = 0
    boot_ms: float = 0.0
    boot_ttft_ms: float = 0.0
    wall_ms: float = 0.0
    chunks: int = 1
    groups: int = 1
    map_reduce: bool = False
    context_resets: int = 0


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "02-baremetal-os" / "kernel.asm").is_file():
            return p
    return Path.cwd()


def default_model_path(repo_root: Path) -> Path:
    env_model = os.environ.get("ASM_LLM_MODEL")
    if env_model:
        return Path(env_model)
    return repo_root / "models" / "qwen3-0.6b-q8_0.asmbin"


def default_ram() -> str:
    return os.environ.get("ASM_LLM_RAM", "2G")


LOADER_ADDR = 0x10000000            # 256 MiB guest-physical load address
INITRD_MAX_BYTES = 0x78000000       # QEMU -initrd refuses files > ~2 GiB


def model_loader_args(model, repo_root: Path):
    """Return (QEMU args, cmdline suffix) for a .asmbin model.

    Models >2 GiB (e.g. Qwen3-4B Q4_0) cannot be passed with -initrd, so use
    QEMU's generic-loader and describe the in-RAM location on the cmdline.
    """
    model = Path(model)
    size = model.stat().st_size
    if size <= INITRD_MAX_BYTES:
        return ["-initrd", str(model)], ""
    stub = Path(repo_root) / "build" / "model_stub.bin"
    stub.parent.mkdir(parents=True, exist_ok=True)
    with open(model, "rb") as f:
        stub.write_bytes(f.read(4096))
    return (
        ["-initrd", str(stub), "-device",
         f"loader,file={model.resolve()},addr={LOADER_ADDR}"],
        f" model_addr={LOADER_ADDR} model_size={size}",
    )


def find_qemu_bin(repo_root: Path) -> str:
    env_bin = os.environ.get("QEMU_BIN")
    if env_bin:
        return env_bin
    on_path = shutil.which("qemu-system-x86_64")
    if on_path:
        return on_path
    shim = repo_root / "build" / "qemu-system-x86_64"
    if shim.is_file():
        return str(shim)
    raise FileNotFoundError(
        "qemu-system-x86_64 not found on PATH or at build/qemu-system-x86_64. "
        "Install QEMU (e.g. `brew install qemu` on macOS) with HVF/KVM support "
        "and make sure the binary is on PATH."
    )


def detect_accel(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "kern.hv_support"], text=True).strip()
            if out == "1":
                return "hvf"
        except Exception:
            pass
        return "tcg"
    if sys_name == "Linux" and os.access("/dev/kvm", os.R_OK | os.W_OK):
        return "kvm"
    return "tcg"


def default_smp() -> int:
    env_smp = os.environ.get("ASM_LLM_SMP")
    if env_smp:
        return max(1, int(env_smp))
    cpus = os.cpu_count() or 4
    if platform.system() == "Darwin":
        try:
            phys = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True).strip())
            return max(1, phys)
        except Exception:
            pass
    return min(cpus, 16)


def accel_flags(accel: str) -> List[str]:
    if accel == "kvm":
        return ["-enable-kvm", "-cpu", "host"]
    if accel == "hvf":
        return ["-accel", "hvf", "-cpu", "host"]
    return ["-accel", "tcg,thread=multi", "-cpu", "max"]


def sanitize_line(text: str) -> str:
    """Flatten newlines/tabs/control chars because console_readline drops < 0x20."""
    cleaned = []
    for ch in text:
        if ord(ch) < 0x20:
            cleaned.append(" ")
        else:
            cleaned.append(ch)
    return re.sub(r"\s+", " ", "".join(cleaned)).strip()


def estimate_tokens(text: str) -> int:
    """Conservative Qwen3 BPE estimate (~4.5 UTF-8 bytes/token + turn overhead)."""
    n = len(text.encode("utf-8"))
    return (n * 2 + 8) // 9 + 8


def chunk_text(text: str, max_bytes: int = 750) -> List[str]:
    """Split sanitized text on word boundaries into <= max_bytes UTF-8 chunks."""
    clean = sanitize_line(text)
    if not clean:
        return []
    words = clean.split(" ")
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for w in words:
        w_bytes = len(w.encode("utf-8"))
        if w_bytes > max_bytes:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            # Hard-split oversized token by characters while respecting UTF-8 byte cap
            buf = ""
            for ch in w:
                if len((buf + ch).encode("utf-8")) > max_bytes:
                    chunks.append(buf)
                    buf = ch
                else:
                    buf += ch
            if buf:
                cur = [buf]
                cur_len = len(buf.encode("utf-8"))
            continue
        added = w_bytes + (1 if cur else 0)
        if cur_len + added > max_bytes:
            chunks.append(" ".join(cur))
            cur = [w]
            cur_len = w_bytes
        else:
            cur.append(w)
            cur_len += added
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _parse_stats(text: str, result: TurnResult) -> TurnResult:
    m_pf = PREFILL_RE.search(text)
    if m_pf:
        result.prefill_tok = int(m_pf.group(1))
        result.prefill_ms = float(m_pf.group(2))
        result.prefill_tps = float(m_pf.group(3))
    m_dc = DECODE_RE.search(text)
    if m_dc:
        result.decode_tok = int(m_dc.group(1))
        result.decode_ms = float(m_dc.group(2))
        result.decode_tps = float(m_dc.group(3))
        result.cores = int(m_dc.group(4))
        if m_dc.group(5):
            result.ctx_used = int(m_dc.group(5))
            result.ctx_max = int(m_dc.group(6))
    m_bt = BOOT_TTFT_RE.search(text)
    if m_bt:
        result.boot_ms = float(m_bt.group(1))
        result.boot_ttft_ms = float(m_bt.group(2))
    if CTX_RESET_RE.search(text):
        result.context_resets += 1
    return result


class BareMetalSession:
    """Context-managed interactive QEMU session backed by 02-baremetal-os."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        kernel: Optional[Path] = None,
        model: Optional[Path] = None,
        smp: Optional[int] = None,
        ram: Optional[str] = None,
        ctx: int = 2048,
        max_tokens: int = 128,
        think: bool = False,
        accel: str = "auto",
        timeout: float = 60.0,
    ):
        self.repo_root = repo_root or find_repo_root()
        self.kernel = kernel or (self.repo_root / "build" / "asm-llm-os.elf")
        self.model = model or default_model_path(self.repo_root)
        self.qemu_bin = find_qemu_bin(self.repo_root)
        self.accel = detect_accel(accel)
        self.smp = smp if smp is not None else default_smp()
        self.ram = ram or default_ram()
        self.ctx = ctx
        self.max_tokens = max_tokens
        self.think = think
        self.timeout = timeout
        self.proc: Optional[subprocess.Popen] = None
        self._buf = b""
        self._dirty = False
        self.boot_ms = 0.0
        self.smp_online = 0
        self.smp_total = 0
        self.model_name = ""

    def __enter__(self) -> "BareMetalSession":
        if self.proc is not None and self.proc.poll() is None:
            raise RuntimeError("Bare-metal session is already running")
        for p in (self.kernel, self.model):
            if not Path(p).is_file():
                raise FileNotFoundError(f"Missing required artifact: {p}")
        loader_args, loader_extra = model_loader_args(self.model, self.repo_root)
        cmdline = (
            f"serial_frames=1 max_tokens={self.max_tokens} ctx={self.ctx} "
            f"think={1 if self.think else 0}{loader_extra}"
        )
        cmd = [
            self.qemu_bin,
            *accel_flags(self.accel),
            "-m", self.ram,
            "-smp", str(self.smp),
            "-kernel", str(self.kernel),
            *loader_args,
            "-append", cmdline,
            "-nographic",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        self._buf = b""
        self._dirty = False
        try:
            banner_bytes = self._read_frame(boot=True)
        except BaseException:
            # Never leak a wedged QEMU process when boot/handshake fails.
            self._terminate()
            raise
        banner = banner_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n")
        m_b = BOOT_LINE_RE.search(banner)
        if m_b:
            self.boot_ms = float(m_b.group(3))
        m_s = SMP_RE.search(banner)
        if m_s:
            self.smp_online = int(m_s.group(1))
            self.smp_total = int(m_s.group(2))
        m_m = BANNER_MODEL_RE.search(banner)
        if m_m:
            self.model_name = m_m.group(1)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _read_frame(self, *, boot: bool = False) -> bytes:
        assert self.proc is not None and self.proc.stdout is not None
        deadline = time.monotonic() + self.timeout
        while SERIAL_FRAME_END not in self._buf:
            if boot and self._buf.endswith(b"\nasm-llm> "):
                raise RuntimeError("Guest does not support framed serial output; rebuild with `make os`")
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._dirty = True
                tail = self._buf[-600:].decode("utf-8", errors="replace")
                raise TimeoutError(f"Timed out waiting for a serial frame; tail:\n{tail}")
            r, _, _ = select.select([self.proc.stdout], [], [], min(rem, 0.25))
            if r:
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                self._buf += chunk
        if SERIAL_FRAME_END in self._buf:
            head, self._buf = self._buf.split(SERIAL_FRAME_END, 1)
            return head.replace(b"\x1d^", SERIAL_FRAME_END).replace(b"\x1d]", b"\x1d")
        self._dirty = True
        raise EOFError("QEMU closed its output before the end of the serial frame")

    def _send_raw_command(self, line: str) -> str:
        if self._dirty:
            raise RuntimeError("Bare-metal serial session lost synchronization; start a new session")
        if self.proc is None or self.proc.poll() is not None or self.proc.stdin is None:
            raise RuntimeError("Bare-metal session is not running")
        try:
            self.proc.stdin.write((line + "\n").encode("utf-8"))
            self.proc.stdin.flush()
            raw = self._read_frame()
        except (EOFError, OSError):
            self._dirty = True
            self._terminate()
            raise
        return raw.decode("utf-8", errors="replace").replace("\r\n", "\n")

    def clear(self) -> str:
        return self._send_raw_command("/clear")

    def set_think(self, enabled: bool) -> str:
        out = self._send_raw_command("/think" if enabled else "/nothink")
        self.think = enabled
        return out

    def ask(self, prompt: str) -> TurnResult:
        clean = sanitize_line(prompt)
        if not clean:
            raise ValueError("Prompt is empty after sanitization")
        if clean.startswith("/") or clean == "exit":
            clean = f"Question: {clean}"
        if len(clean.encode("utf-8")) > 1000:
            raise ValueError(
                f"Single-turn prompt is {len(clean.encode('utf-8'))} bytes (max 1000 for 1024 B console line buffer). "
                "Use analyze_text() for automatic multi-chunk KV-cache ingestion."
            )
        t0 = time.monotonic()
        raw = self._send_raw_command(clean)
        wall_ms = (time.monotonic() - t0) * 1000.0

        # Strip echoed input line at the top
        if "\n" in raw:
            first_line, body = raw.split("\n", 1)
            if first_line.strip() == clean or clean.startswith(first_line.strip()):
                raw_body = body
            else:
                raw_body = raw
        else:
            raw_body = raw

        m_pf = PREFILL_RE.search(raw_body)
        reply = raw_body[: m_pf.start()].strip() if m_pf else raw_body.strip()
        res = TurnResult(reply=reply, boot_ms=self.boot_ms, wall_ms=wall_ms)
        return _parse_stats(raw_body, res)

    def _reserve_tokens(self) -> int:
        return max(384, self.max_tokens + 160)

    def _summarize_group(self, group: List[str], reply: str) -> str:
        """Keep a model gist plus verbatim head/tail so boundary facts survive reduce."""
        joined = " ".join(group)
        body = reply.strip()[:300] or joined[:300]
        head = joined[:120].strip()
        tail = joined[-120:].strip()
        parts = []
        if head:
            parts.append(f"HEAD: {head}")
        if body:
            parts.append(f"SUMMARY: {body}")
        if tail:
            parts.append(f"TAIL: {tail}")
        return "\n".join(parts)[:600]

    def _map_groups(self, items: List[str], label: str, summary_prompt: str) -> Tuple[List[str], int]:
        """Ingest items, summarizing each context-sized group before it overflows."""
        reserve = self._reserve_tokens()
        summaries: List[str] = []
        group: List[str] = []
        ctx_used = 0
        predicted: Optional[int] = None
        resets = 0
        self.clear()
        for idx, item in enumerate(items, 1):
            prompt = f"{label} {idx}/{len(items)}: {item} -- Reply with just OK."
            need = predicted if predicted is not None else len(prompt.encode("utf-8"))
            if group and ctx_used + need + reserve > self.ctx:
                r = self.ask(summary_prompt)
                resets += r.context_resets
                summaries.append(self._summarize_group(group, r.reply))
                self.clear()
                group, ctx_used, predicted = [], 0, None
            r = self.ask(prompt)
            resets += r.context_resets
            if r.ctx_used:
                delta = r.ctx_used - ctx_used if r.ctx_used > ctx_used else r.ctx_used
                predicted = max(int(delta * 1.1) + 8, 1)
                ctx_used = r.ctx_used
            group.append(item)
        if group:
            r = self.ask(summary_prompt)
            resets += r.context_resets
            summaries.append(self._summarize_group(group, r.reply))
        return summaries, resets

    def analyze_text(self, text: str, instruction: str, chunk_bytes: int = 750) -> TurnResult:
        """Ingest text, then answer `instruction`.

        Inputs that fit the KV-cache use one persistent context (the fast path).
        Larger inputs are summarized per context-sized group and then reduced, so
        the kernel never silently drops early chunks via its context-full reset.
        """
        clean_instr = sanitize_line(instruction)
        clean_text = sanitize_line(text)
        combined = f"{clean_text} {clean_instr}".strip() if clean_text else clean_instr
        if len(combined.encode("utf-8")) <= 900:
            return self.ask(combined)

        chunks = chunk_text(clean_text, max_bytes=chunk_bytes)
        total = len(chunks)
        if not chunks:
            res = self.ask(clean_instr)
            res.chunks = 0
            return res

        self.clear()
        reserve = self._reserve_tokens()
        summaries: List[str] = []
        group: List[str] = []
        ctx_used = 0
        predicted: Optional[int] = None
        resets = 0

        for i, chunk in enumerate(chunks, 1):
            prompt = f"Context part {i}/{total}: {chunk} -- Reply with just OK."
            need = predicted if predicted is not None else len(prompt.encode("utf-8"))
            if group and ctx_used + need + reserve > self.ctx:
                r = self.ask(MAP_SUMMARY_PROMPT)
                resets += r.context_resets
                summaries.append(self._summarize_group(group, r.reply))
                self.clear()
                group, ctx_used, predicted = [], 0, None
            r = self.ask(prompt)
            resets += r.context_resets
            if r.ctx_used:
                delta = r.ctx_used - ctx_used if r.ctx_used > ctx_used else r.ctx_used
                predicted = max(int(delta * 1.1) + 8, 1)
                ctx_used = r.ctx_used
            group.append(chunk)

        if not summaries:
            res = self.ask(clean_instr)
            res.chunks = total
            res.groups = 1
            res.context_resets += resets
            return res

        r = self.ask(MAP_SUMMARY_PROMPT)
        resets += r.context_resets
        summaries.append(self._summarize_group(group, r.reply))
        groups = len(summaries)
        rounds = 0

        # Reduce summaries until they fit alongside the final instruction.
        while True:
            self.clear()
            ctx_used = 0
            predicted = None
            fits = True
            fit_resets = 0
            for i, s in enumerate(summaries, 1):
                prompt = f"Summary {i}/{len(summaries)}: {s} -- Reply with just OK."
                need = predicted if predicted is not None else len(prompt.encode("utf-8"))
                if ctx_used + need + reserve > self.ctx:
                    fits = False
                    break
                r = self.ask(prompt)
                fit_resets += r.context_resets
                if r.ctx_used:
                    delta = r.ctx_used - ctx_used if r.ctx_used > ctx_used else r.ctx_used
                    predicted = max(int(delta * 1.1) + 8, 1)
                    ctx_used = r.ctx_used
            if fits and not fit_resets:
                res = self.ask(clean_instr)
                res.chunks = total
                res.groups = groups
                res.map_reduce = True
                res.context_resets += resets + fit_resets
                return res
            if rounds >= 5 or len(summaries) <= 1:
                # Last resort: hard byte cap so the final turn cannot reset.
                budget = max(200, self.ctx - reserve - estimate_tokens(clean_instr))
                summaries = ["\n".join(summaries)[:budget]]
                rounds += 1
                if rounds >= 7:
                    self.clear()
                    res = self.ask(clean_instr)
                    res.chunks = total
                    res.groups = groups
                    res.map_reduce = True
                    res.context_resets += resets
                    return res
                continue
            summaries, map_resets = self._map_groups(summaries, "Summary", REDUCE_SUMMARY_PROMPT)
            resets += map_resets
            rounds += 1

    def _terminate(self) -> None:
        """Kill and reap the VM immediately (used when graceful close cannot work)."""
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except Exception:
                pass
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def close(self) -> int:
        if self.proc is None:
            return 0
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(b"/halt\n")
                self.proc.stdin.flush()
                self.proc.communicate(timeout=15.0)
        except Exception:
            self._terminate()
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        return self.proc.returncode or 0


def run_oneshot(
    prompt: str,
    repo_root: Optional[Path] = None,
    kernel: Optional[Path] = None,
    model: Optional[Path] = None,
    smp: Optional[int] = None,
    ram: Optional[str] = None,
    ctx: int = 2048,
    max_tokens: int = 128,
    think: bool = False,
    accel: str = "auto",
    timeout: float = 60.0,
) -> TurnResult:
    repo = repo_root or find_repo_root()
    kern = kernel or (repo / "build" / "asm-llm-os.elf")
    mod = model or default_model_path(repo)
    ram = ram or default_ram()
    for p in (kern, mod):
        if not Path(p).is_file():
            raise FileNotFoundError(f"Missing required artifact: {p}")
    clean = sanitize_line(prompt)
    if not clean:
        raise ValueError("Prompt is empty after sanitization")
    esc = clean.replace("\\", "\\\\").replace('"', '\\"')
    loader_args, loader_extra = model_loader_args(mod, repo)
    cmdline = f'prompt="{esc}" max_tokens={max_tokens} ctx={ctx} think={1 if think else 0} shutdown=1{loader_extra}'

    if "\n" in prompt or len(cmdline.encode("utf-8")) > 950:
        with BareMetalSession(
            repo_root=repo, kernel=kern, model=mod, smp=smp, ram=ram,
            ctx=ctx, max_tokens=max_tokens, think=think, accel=accel, timeout=timeout,
        ) as vm:
            return vm.analyze_text(prompt, "Answer the request above concisely.")

    qemu_bin = find_qemu_bin(repo)
    resolved_accel = detect_accel(accel)
    resolved_smp = smp if smp is not None else default_smp()
    cmd = [
        qemu_bin,
        *accel_flags(resolved_accel),
        "-m", ram,
        "-smp", str(resolved_smp),
        "-kernel", str(kern),
        *loader_args,
        "-append", cmdline,
        "-nographic",
    ]
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, timeout=timeout, check=True)
    wall_ms = (time.monotonic() - t0) * 1000.0
    out = res.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")

    marker = f"Prompt: {clean}\n"
    idx = out.find(marker)
    body = out[idx + len(marker) :] if idx != -1 else out
    m_pf = PREFILL_RE.search(body)
    reply = body[: m_pf.start()].strip() if m_pf else body.strip()
    turn = TurnResult(reply=reply, wall_ms=wall_ms)
    return _parse_stats(out, turn)


def cmd_ask(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        prompt = sys.stdin.read().strip()
    if not sanitize_line(prompt):
        print("error: provide a prompt or pipe text on stdin", file=sys.stderr)
        return 2
    res = run_oneshot(
        prompt=prompt,
        model=args.model,
        ram=args.ram,
        smp=args.smp,
        max_tokens=args.max_tokens,
        ctx=args.ctx,
        think=args.think,
        accel=args.accel,
    )
    if args.json:
        print(json.dumps(dataclasses.asdict(res), indent=2))
    else:
        print(res.reply)
        print(
            f"\n[baremetal] boot={res.boot_ms:.2f}ms | "
            f"prefill={res.prefill_tps:.2f} tok/s | "
            f"decode={res.decode_tps:.2f} tok/s (cores={res.cores}, ctx={res.ctx_used}/{res.ctx_max})",
            file=sys.stderr,
        )
    return 0


def cmd_triage(args: argparse.Namespace) -> int:
    if args.file:
        try:
            text = Path(args.file).read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"error: cannot read --file {args.file}: {e}", file=sys.stderr)
            return 2
    else:
        text = sys.stdin.read()
    if not sanitize_line(text):
        print("error: empty input for triage (use --file or pipe stdin)", file=sys.stderr)
        return 2
    instruction = args.instruction or TASK_PROMPTS[args.task]
    with BareMetalSession(
        model=args.model,
        ram=args.ram,
        smp=args.smp,
        max_tokens=args.max_tokens,
        ctx=args.ctx,
        think=args.think,
        accel=args.accel,
    ) as vm:
        res = vm.analyze_text(text, instruction)
    if args.json:
        print(json.dumps(dataclasses.asdict(res), indent=2))
    else:
        print(res.reply)
        print(
            f"\n[baremetal] chunks={res.chunks} | boot={res.boot_ms:.2f}ms | "
            f"decode={res.decode_tps:.2f} tok/s (cores={res.cores}, ctx={res.ctx_used}/{res.ctx_max})",
            file=sys.stderr,
        )
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    repo = find_repo_root()
    qemu_bin = find_qemu_bin(repo)
    accel = detect_accel(args.accel)
    smp = args.smp if args.smp is not None else default_smp()
    model = Path(args.model) if args.model else default_model_path(repo)
    ram = args.ram or default_ram()
    loader_args, loader_extra = model_loader_args(model, repo)
    cmdline = f"max_tokens={args.max_tokens} ctx={args.ctx} think={1 if args.think else 0}{loader_extra}"
    cmd = [
        qemu_bin,
        *accel_flags(accel),
        "-m", ram,
        "-smp", str(smp),
        "-kernel", str(repo / "build" / "asm-llm-os.elf"),
        *loader_args,
        "-append", cmdline,
        "-nographic",
    ]
    return subprocess.call(cmd)


def cmd_bench(args: argparse.Namespace) -> int:
    prompt = "Explain the difference between L1, L2, and L3 CPU caches in two sentences."
    max_cores = args.smp if args.smp is not None else default_smp()
    core_counts = sorted(set([1, max(1, max_cores // 2), max_cores]))
    baseline_reply = None
    print(f"Benchmarking 02-baremetal-os (accel={detect_accel(args.accel)}, prompt={prompt!r})")
    print(f"{'Cores':>5} | {'Boot(ms)':>8} | {'Prefill t/s':>11} | {'Decode t/s':>10} | {'Wall(ms)':>8} | Determinism")
    print("-" * 74)
    for c in core_counts:
        res = run_oneshot(prompt, smp=c, max_tokens=args.max_tokens, accel=args.accel)
        if baseline_reply is None:
            baseline_reply = res.reply
            det = "BASELINE"
        else:
            det = "EXACT" if res.reply == baseline_reply else "MISMATCH"
        print(
            f"{res.cores:5d} | {res.boot_ms:8.2f} | {res.prefill_tps:11.2f} | "
            f"{res.decode_tps:10.2f} | {res.wall_ms:8.1f} | {det}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--smp", type=int, default=None, help="vCPU cores (default: physical CPUs)")
        p.add_argument("--max-tokens", type=int, default=128)
        p.add_argument("--ctx", type=int, default=2048)
        p.add_argument("--think", action="store_true")
        p.add_argument("--accel", choices=["auto", "hvf", "kvm", "tcg"], default="auto")
        p.add_argument("--model", default=None,
                       help="Path to .asmbin model (default: $ASM_LLM_MODEL or models/qwen3-0.6b-q8_0.asmbin)")
        p.add_argument("--ram", default=None, help="QEMU -m RAM size (default: $ASM_LLM_RAM or 2G)")

    p_ask = sub.add_parser("ask", help="One-shot inference inside an ephemeral bare-metal micro-VM")
    add_common(p_ask)
    p_ask.add_argument("--json", action="store_true")
    p_ask.add_argument("prompt", nargs="*")
    p_ask.set_defaults(func=cmd_ask)

    p_tri = sub.add_parser("triage", help="Analyze a file or stdin inside an air-gapped micro-VM")
    add_common(p_tri)
    p_tri.add_argument("--file", help="Path to log/code/text file (reads stdin if omitted)")
    p_tri.add_argument("--task", choices=sorted(TASK_PROMPTS), default="log")
    p_tri.add_argument("--instruction", help="Custom instruction overriding --task")
    p_tri.add_argument("--json", action="store_true")
    p_tri.set_defaults(func=cmd_triage)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn bare-metal serial console")
    add_common(p_chat)
    p_chat.set_defaults(func=cmd_chat)

    p_bench = sub.add_parser("bench", help="Benchmark SMP scaling and determinism")
    add_common(p_bench)
    p_bench.set_defaults(func=cmd_bench)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
