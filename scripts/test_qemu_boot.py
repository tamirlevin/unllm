#!/usr/bin/env python3
"""
QEMU boot smoke test for the asm-llm bare-metal OS (Phase 2), driven over serial.

  banner : boot, wait for the first `asm-llm> ` prompt, check the banner.
  gen    : boot with a batch prompt (prompt=... shutdown=1), check the banner,
           the generated text and the prefill/decode stats lines.

Boots either -kernel/-initrd (default) or a GRUB ISO (--iso). Uses KVM when
available (--accel kvm, -cpu host) or TCG (--accel tcg, -cpu max; very slow).

Examples:
  scripts/test_qemu_boot.py gen --model models/qwen3-0.6b-q8_0.asmbin \
      --expect-model Qwen3-0.6B --accel kvm --expect-text assist
  scripts/test_qemu_boot.py banner --iso build/asm-llm-os.iso --accel kvm

Exit status 0 = all assertions passed, 1 = assertion failed, 2 = usage/setup.
"""
import argparse
import os
import re
import select
import shutil
import subprocess
import sys
import time

BANNER_RE = re.compile(
    rb"Model\s*:\s*(Qwen3-[0-9.]+B) (Q[48]_0) \((\d+) MiB @ (0x[0-9a-fA-F]+), (\d+)L, ctx=(\d+)\)"
)
CPU_RE = re.compile(rb"CPU\s*:\s*([^\r\n]*)")
SMP_RE = re.compile(rb"SMP\s*:\s*(\d+)/(\d+)\s+x86-64 cores online")
PREFILL_RE = re.compile(rb"\[asm-llm-os\] prefill:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s\)")
DECODE_RE = re.compile(
    rb"\[asm-llm-os\] decode\s*:\s*(\d+) tok in ([0-9.]+) ms \(([0-9.]+) tok/s, cores=(\d+)\)"
)


def find_qemu_bin():
    env_bin = os.environ.get("QEMU_BIN")
    if env_bin:
        return env_bin
    on_path = shutil.which("qemu-system-x86_64")
    if on_path:
        return on_path
    repo_shim = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "qemu-system-x86_64")
    if os.path.isfile(repo_shim):
        return repo_shim
    return "qemu-system-x86_64"


LOADER_ADDR = 0x10000000          # 256 MiB — below the 3 GiB guest RAM top


def ram_to_mib(value: str) -> float:
    m = re.fullmatch(r"\s*(\d+)\s*([GgMm]?)\s*", value)
    if not m:
        return 0.0
    n = int(m.group(1))
    unit = m.group(2).lower()
    return n * 1024 if unit == "g" else (n if unit == "m" else n / 1048576.0)


def prepare_loader(model: str):
    """Create a tiny Multiboot stub module for models loaded via QEMU loader."""
    stub = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "build", "model_stub.bin")
    with open(model, "rb") as f:
        head = f.read(4096)
    os.makedirs(os.path.dirname(stub), exist_ok=True)
    with open(stub, "wb") as f:
        f.write(head)
    return stub, os.path.getsize(model)


def build_cmd(a):
    cpu = "host" if a.accel in ("kvm", "hvf") else "max"
    if a.accel == "kvm":
        accel = ["-enable-kvm"]
    elif a.accel == "hvf":
        accel = ["-accel", "hvf"]
    else:
        accel = ["-accel", "tcg,thread=multi"]
    cmd = [find_qemu_bin(), *accel, "-cpu", cpu, "-m", a.ram, "-smp", str(a.smp)]
    if a.iso:
        cmd += ["-cdrom", a.iso, "-boot", "d"]
    else:
        cmd += ["-kernel", a.kernel]
        extra = ""
        if a.loader:
            # QEMU -initrd rejects files >2 GiB; load the model into guest RAM
            # with the generic loader and describe it on the kernel cmdline.
            stub, size = prepare_loader(a.model)
            cmd += ["-initrd", stub,
                    "-device", f"loader,file={os.path.abspath(a.model)},addr={LOADER_ADDR}"]
            extra = f" model_addr={LOADER_ADDR} model_size={size}"
            if a.mode != "gen":
                cmd += ["-append", extra.strip()]
        else:
            cmd += ["-initrd", a.model]
        if a.mode == "gen":
            escaped = a.prompt.replace("\\", "\\\\").replace('"', '\\"')
            cmd += ["-append", f'prompt="{escaped}" max_tokens={a.max_tokens} think=0 shutdown=1{extra}']
    cmd += [
        "-display", "none", "-no-reboot",
        "-chardev", "stdio,id=s0,mux=on,signal=off",
        "-serial", "chardev:s0", "-mon", "chardev=s0",
        "-device", "isa-debug-exit,iobase=0x501,iosize=0x02",
    ]
    return cmd


def run_qemu(cmd, goal, timeout):
    """Run QEMU, return (output bytes, goal_seen, exit code, elapsed)."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, bufsize=0)
    buf, seen = b"", False
    end = t0 + timeout
    while time.time() < end:
        r, _, _ = select.select([p.stdout], [], [], 0.5)
        if r:
            d = os.read(p.stdout.fileno(), 65536)
            if not d:
                break
            sys.stdout.buffer.write(d)
            sys.stdout.buffer.flush()
            buf += d
            if goal.search(buf):
                seen = True
                break
        elif p.poll() is not None:
            break
    if seen:  # drain briefly: gen mode prints the stats lines just before poweroff
        drain_end = time.time() + 3
        while time.time() < drain_end:
            r, _, _ = select.select([p.stdout], [], [], 0.2)
            if r:
                d = os.read(p.stdout.fileno(), 65536)
                if not d:
                    break
                sys.stdout.buffer.write(d)
                buf += d
            elif p.poll() is not None:
                break
    if p.poll() is None:
        p.kill()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    return buf, seen, p.returncode, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["banner", "gen"])
    ap.add_argument("--kernel", default="build/asm-llm-os.elf")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--loader", action="store_true",
                    help="load model via QEMU generic-loader at 256 MiB (required for models >2 GiB)")
    ap.add_argument("--iso", help="boot this GRUB ISO instead of -kernel/-initrd (banner mode only)")
    ap.add_argument("--accel", choices=["kvm", "hvf", "tcg"], default="kvm")
    ap.add_argument("--ram", default="2G")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=0, help="seconds (default: 120 kvm/hvf / 3600 tcg)")
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--expect-model", help="e.g. Qwen3-0.6B (exact banner model name)")
    ap.add_argument("--expect-text", help="substring the generated reply must contain")
    ap.add_argument("--min-decode-toks", type=float, default=0.0, help="fail if decode tok/s is lower")
    ap.add_argument("--log", help="write raw serial output here")
    a = ap.parse_args()

    if a.iso and a.mode == "gen":
        ap.error("--iso supports banner mode only (the ISO's cmdline is fixed at build time)")
    if "\n" in a.prompt or "\r" in a.prompt:
        print("error: --prompt must be a single line", file=sys.stderr)
        return 2
    for path in ([a.iso] if a.iso else [a.kernel, a.model]):
        if not os.path.isfile(path):
            print(f"error: missing file: {path}", file=sys.stderr)
            return 2
    if a.accel == "kvm" and not os.access("/dev/kvm", os.R_OK | os.W_OK):
        print("error: --accel kvm but /dev/kvm is not accessible", file=sys.stderr)
        return 2
    if a.loader:
        model_mib = os.path.getsize(a.model) / 1048576.0
        ram_mib = ram_to_mib(a.ram)
        if ram_mib < model_mib + 900:
            print(f"error: --ram {a.ram} is too small for a {model_mib:.0f} MiB model "
                  f"loaded at {LOADER_ADDR:#x} (need >= {int(model_mib + 900)} MiB)", file=sys.stderr)
            return 2
    timeout = a.timeout or (120 if a.accel in ("kvm", "hvf") else 3600)

    cmd = build_cmd(a)
    print("CMD:", " ".join(cmd), flush=True)
    goal = re.compile(rb"asm-llm> " if a.mode == "banner" else rb"\[asm-llm-os\] decode\s*:")
    buf, seen, rc, elapsed = run_qemu(cmd, goal, timeout)
    if a.log:
        with open(a.log, "wb") as f:
            f.write(buf)

    failures = []

    def check(cond, msg):
        print(f"[test] {'PASS' if cond else 'FAIL'}: {msg}")
        if not cond:
            failures.append(msg)

    check(seen, f"reached {'prompt' if a.mode == 'banner' else 'end of generation'} within {timeout}s")
    m = BANNER_RE.search(buf)
    check(m is not None, "banner has `Model : Qwen3-<N>B Q8_0 (<MiB> MiB @ <addr>, <L>L, ctx=<N>)`")
    if m:
        name, _, mib, _, layers, ctx = m.groups()
        print(f"[test] banner: model={name.decode()} size={mib.decode()} MiB layers={layers.decode()} ctx={ctx.decode()}")
        if a.expect_model:
            check(name.decode() == a.expect_model,
                  f"banner model is {a.expect_model} (got {name.decode()})")
    c = CPU_RE.search(buf)
    check(c is not None, "banner has a CPU line")
    if c:
        print(f"[test] cpu: {c.group(1).decode(errors='replace').strip()}")
        check(b"AVX2" in c.group(1), "CPU line reports AVX2")
    s = SMP_RE.search(buf)
    check(s is not None and s.group(1) == s.group(2) and int(s.group(1)) == a.smp,
          f"all {a.smp} cores online")

    if a.mode == "gen":
        pm = re.search(rb"Prompt: " + re.escape(a.prompt.encode()) + rb"[ \t]*\r?\n(.*?)\r?\n\[asm-llm-os\] prefill",
                       buf, re.S)
        reply = pm.group(1).decode("utf-8", "replace").strip() if pm else ""
        print(f"[test] reply: {reply!r}")
        check(bool(reply), "model produced a non-empty reply")
        if a.expect_text:
            check(a.expect_text.lower() in reply.lower(), f"reply contains {a.expect_text!r}")
        pf, dc = PREFILL_RE.search(buf), DECODE_RE.search(buf)
        check(pf is not None, "prefill stats line present")
        check(dc is not None, "decode stats line present")
        if pf:
            print(f"[test] prefill: {pf.group(1).decode()} tok, {pf.group(3).decode()} tok/s")
        if dc:
            n, tps = int(dc.group(1)), float(dc.group(3))
            print(f"[test] decode : {n} tok, {tps} tok/s, cores={dc.group(4).decode()}")
            check(0 < n <= a.max_tokens, f"decoded 1..{a.max_tokens} tokens (got {n})")
            if a.min_decode_toks:
                check(tps >= a.min_decode_toks, f"decode >= {a.min_decode_toks} tok/s (got {tps})")

    print(f"[test] elapsed={elapsed:.1f}s qemu_exit={rc}")
    print("[test] RESULT:", "FAIL" if failures else "OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
