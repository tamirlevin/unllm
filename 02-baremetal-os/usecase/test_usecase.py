#!/usr/bin/env python3
"""
End-to-end test suite for the 02-baremetal-os use case (`baremetal_ai.py`).

Tests the compiled 25 KB Multiboot 1 kernel (`build/asm-llm-os.elf`) and
exported model (`models/qwen3-0.6b-q8_0.asmbin`) live inside QEMU HVF/KVM:
  1. Multiboot 1 ELF integrity (header magic, static size < 32 KB)
  2. One-shot micro-VM inference + boot/prefill/decode telemetry
  3. Persistent multi-turn KV-cache recall, /clear isolation, and /halt exit
  4. Multi-line log triage (> 1 KB input, auto-chunked across KV-cache turns)
  5. Multi-core SMP determinism (1 vCPU vs N vCPUs exact output parity)
  6. CLI `ask --json` subprocess contract
"""
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baremetal_ai as bai  # noqa: E402


REPO_ROOT = bai.find_repo_root()
KERNEL_PATH = REPO_ROOT / "build" / "asm-llm-os.elf"
MODEL_PATH = REPO_ROOT / "models" / "qwen3-0.6b-q8_0.asmbin"
CLI_PATH = Path(__file__).resolve().parent / "baremetal_ai.py"


class SerialFramingTests(unittest.TestCase):
    def test_marker_text_and_escaped_control_bytes_stay_in_their_turn(self):
        with patch.object(bai, "find_qemu_bin", return_value="unused"):
            vm = bai.BareMetalSession(accel="tcg", smp=1)

        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as serial, os.fdopen(write_fd, "wb") as guest:
            vm.proc = SimpleNamespace(stdin=io.BytesIO(), stdout=serial, poll=lambda: None)
            guest.write(
                b"Explain asm-llm> here\n"
                b"Example: asm-llm> echo, then \x1d]^ and \x1d^ before the end.\n\x1e"
                b"What is next?\nA fresh reply.\n\x1e"
            )
            guest.flush()

            first = vm.ask("Explain asm-llm> here")
            second = vm.ask("What is next?")

        self.assertEqual(first.reply, "Example: asm-llm> echo, then \x1d^ and \x1e before the end.")
        self.assertEqual(second.reply, "A fresh reply.")


class BareMetalUseCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not KERNEL_PATH.is_file():
            raise unittest.SkipTest(f"Missing built kernel: {KERNEL_PATH}")
        if not MODEL_PATH.is_file():
            raise unittest.SkipTest(f"Missing exported model: {MODEL_PATH}")
        cls.smp = bai.default_smp()

    def test_01_kernel_elf_and_multiboot_header(self):
        data = KERNEL_PATH.read_bytes()
        self.assertLess(len(data), 32768, "Bare-metal kernel should remain under 32 KiB")
        self.assertEqual(data[:4], b"\x7fELF", "Kernel must be an ELF binary")
        # Multiboot 1 magic (0x1BADB002) must appear in the first 8192 bytes, 4-byte aligned
        head = data[:8192]
        magic_le = struct.pack("<I", 0x1BADB002)
        idx = head.find(magic_le)
        self.assertNotEqual(idx, -1, "Multiboot 1 header magic missing in first 8 KiB")
        self.assertEqual(idx % 4, 0, "Multiboot 1 header must be 4-byte aligned")
        magic, flags, checksum = struct.unpack_from("<III", head, idx)
        self.assertEqual((magic + flags + checksum) & 0xFFFFFFFF, 0, "Invalid Multiboot checksum")

    def test_02_oneshot_batch_and_telemetry(self):
        res = bai.run_oneshot(
            "What is 7 * 8? Reply with just the number.",
            smp=self.smp,
            max_tokens=16,
        )
        self.assertIn("56", res.reply)
        self.assertEqual(res.cores, self.smp)
        self.assertGreater(res.boot_ms, 0.0)
        self.assertGreater(res.prefill_tps, 0.0)
        self.assertGreater(res.decode_tps, 0.0)
        self.assertGreater(res.ctx_used, 0)
        self.assertEqual(res.ctx_max, 2048)

    def test_03_persistent_session_multiturn_and_clear(self):
        with bai.BareMetalSession(smp=self.smp, max_tokens=48) as vm:
            self.assertEqual(vm.model_name, "Qwen3-0.6B")
            self.assertEqual(vm.smp_online, self.smp)

            t1 = vm.ask("My project codename is Cobalt9 and the service port is 8443. Reply with just OK.")
            self.assertGreater(t1.ctx_used, 0)

            t2 = vm.ask("What is my project codename and service port?")
            self.assertIn("Cobalt9", t2.reply)
            self.assertIn("8443", t2.reply)
            self.assertGreater(t2.ctx_used, t1.ctx_used)

            clear_out = vm.clear()
            self.assertIn("[chat] history cleared", clear_out)

            t3 = vm.ask("What is my project codename?")
            self.assertNotIn("Cobalt9", t3.reply)
            self.assertLess(t3.ctx_used, t2.ctx_used)
        self.assertEqual(vm.proc.returncode, 0)

    def test_04_triage_multiline_log_chunked(self):
        # Deliberately > 1100 bytes so it exercises multi-chunk KV-cache ingestion
        # past the OS's 1024-byte console line buffer.
        filler = " ".join(
            f"[2026-11-30T09:00:{i:02d}Z] INFO worker-{i % 4} heartbeat ok latency_ms={12 + (i % 5)}"
            for i in range(18)
        )
        log_blob = (
            f"{filler}\n"
            "[2026-11-30T09:01:02Z] ERROR api-gateway: request_id=req_991 failed with unhandled exception\n"
            "Traceback (most recent call last):\n"
            '  File "/srv/app/billing.py", line 42, in compute_unit_price\n'
            "    return total_cents / item_count\n"
            "ZeroDivisionError: division by zero (item_count=0 on SKU=TRIAL-FREE)\n"
        )
        self.assertGreater(len(log_blob.encode("utf-8")), 1100)

        with bai.BareMetalSession(smp=self.smp, max_tokens=96) as vm:
            res = vm.analyze_text(
                log_blob,
                "What exception occurred in billing.py and which variable was 0? Answer in one short sentence.",
                chunk_bytes=650,
            )
        self.assertGreaterEqual(res.chunks, 2)
        self.assertIn("ZeroDivisionError", res.reply)
        self.assertTrue("item_count" in res.reply or "0" in res.reply)

    def test_05_smp_determinism_1_vs_n_cores(self):
        if self.smp < 2:
            self.skipTest("Need >= 2 vCPUs to verify SMP determinism")
        prompt = "Explain why L1 CPU cache is faster than RAM in one concise sentence."
        r1 = bai.run_oneshot(prompt, smp=1, max_tokens=32)
        rn = bai.run_oneshot(prompt, smp=self.smp, max_tokens=32)
        self.assertEqual(r1.cores, 1)
        self.assertEqual(rn.cores, self.smp)
        self.assertEqual(r1.reply, rn.reply, "Multi-core SMP output must match 1-core output exactly")

    def test_06_cli_ask_json(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(CLI_PATH),
                "ask",
                "--smp", str(self.smp),
                "--max-tokens", "16",
                "--json",
                "What is the capital of Japan? Reply with one word.",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertIn("Tokyo", payload["reply"])
        self.assertEqual(payload["cores"], self.smp)
        self.assertGreater(payload["decode_tps"], 0.0)


    def _triage_cli(self, args, stdin_text=None):
        proc = subprocess.run(
            [
                sys.executable,
                str(CLI_PATH),
                "triage",
                "--smp", str(self.smp),
                "--max-tokens", "32",
                "--json",
                *args,
            ],
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_07_special_characters_batch_and_repl(self):
        batch_prompt = 'Reply with just OK. Context: "quoted" \'single\' C:\\temp\\x.txt 100% done \\'
        batch = bai.run_oneshot(batch_prompt, smp=self.smp, max_tokens=8)
        self.assertTrue(batch.reply.strip())
        self.assertGreater(batch.decode_tok, 0)

        # Multiline / long prompt fallback in run_oneshot (uses REPL session)
        fallback_prompt = 'Line 1: "quoted" C:\\path\\to\\file\nLine 2: What is 3 + 4? Reply with just 7.'
        fallback = bai.run_oneshot(fallback_prompt, smp=self.smp, max_tokens=16)
        self.assertIn("7", fallback.reply)
        self.assertGreater(fallback.decode_tok, 0)

        with bai.BareMetalSession(smp=self.smp, max_tokens=8) as vm:
            repl = vm.ask('Reply with just OK. He said "it\'s fine" at C:\\tmp\\x.txt \\ in asm-llm> here.')
            next_turn = vm.ask("What is 2 + 2? Reply with just the number.")
        self.assertTrue(repl.reply.strip())
        self.assertGreater(repl.decode_tok, 0)
        self.assertGreater(next_turn.decode_tok, 0)
        self.assertGreater(next_turn.ctx_used, repl.ctx_used)

    def test_08_triage_cli_stdin_file_tasks(self):
        log_payload = self._triage_cli(
            [],
            "2026-11-30 ERROR disk full on /dev/sda1; service api-gateway crashed\n",
        )
        self.assertTrue(log_payload["reply"].strip())
        self.assertGreaterEqual(log_payload["chunks"], 1)
        self.assertEqual(log_payload["context_resets"], 0)
        self.assertIn("disk", log_payload["reply"].lower())

        code_payload = self._triage_cli(
            ["--task", "code"],
            "def div(a, b):\n    return a / b\n",
        )
        self.assertTrue(code_payload["reply"].strip())
        self.assertIn("div", code_payload["reply"])

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(
                "The quarterly report shows revenue up 12 percent. Costs fell 3 percent. "
                "Customer retention improved to 91 percent. Hiring slowed in Q3."
            )
            path = f.name
        try:
            summary_payload = self._triage_cli(["--task", "summarize", "--file", path])
        finally:
            os.unlink(path)
        self.assertTrue(summary_payload["reply"].strip())
        self.assertIn("revenue", summary_payload["reply"].lower())

    def test_09_think_mode_toggle(self):
        with bai.BareMetalSession(smp=self.smp, max_tokens=16) as vm:
            out = vm.set_think(True)
            self.assertIn("think=1", out)
            self.assertTrue(vm.think)
            thinking = vm.ask("What is 2 + 2? Reply with just the number.")
            self.assertTrue(thinking.reply.strip())
            self.assertIn("<think>", thinking.reply)
            self.assertGreater(thinking.decode_tok, 0)

            out = vm.set_think(False)
            self.assertIn("think=0", out)
            self.assertFalse(vm.think)
            # Clear unclosed <think> block from prior truncated reasoning turn
            vm.clear()
            answer = vm.ask("What is 9 * 9? Reply with just the number.")
            self.assertIn("81", answer.reply)

        proc = subprocess.run(
            [
                sys.executable,
                str(CLI_PATH),
                "ask",
                "--think",
                "--smp", str(self.smp),
                "--max-tokens", "8",
                "--json",
                "What is 2 + 2?",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["reply"].strip())
        self.assertIn("<think>", payload["reply"])
        self.assertGreater(payload["decode_tok"], 0)

    def test_10_context_map_reduce_above_small_ctx(self):
        lines = [
            f"[2026-11-30T09:{i:02d}:00Z] INFO worker-{i % 4} processed batch {i} "
            f"in {100 + i} ms queue_depth={i % 7} cache_hits={i * 3}"
            for i in range(14)
        ]
        text = "BEGIN_MARKER=alpha-991\n" + "\n".join(lines) + "\nEND_MARKER=omega-442"
        with bai.BareMetalSession(smp=self.smp, max_tokens=32, ctx=1024) as vm:
            res = vm.analyze_text(
                text,
                "What are the exact values of BEGIN_MARKER and END_MARKER? Answer briefly.",
            )
        self.assertGreaterEqual(res.chunks, 2)
        self.assertTrue(res.map_reduce)
        self.assertGreaterEqual(res.groups, 2)
        self.assertEqual(res.context_resets, 0)
        self.assertIn("alpha-991", res.reply)
        self.assertIn("omega-442", res.reply)

    def test_11_oversized_ask_rejected_and_session_recovers(self):
        with bai.BareMetalSession(smp=self.smp, max_tokens=16) as vm:
            with self.assertRaises(ValueError):
                vm.ask("x" * 1001)
            with self.assertRaises(ValueError):
                vm.ask("   \n\t\x07  ")
            res = vm.ask("What is 2 + 2?")
            self.assertIn("4", res.reply)
            slash_res = vm.ask("/halt is a bare-metal command; reply with just OK.")
            self.assertTrue(slash_res.reply.strip())

    def test_12_invalid_paths_and_boot_cleanup(self):
        with self.assertRaises(FileNotFoundError):
            bai.run_oneshot("Hello", model=Path("/definitely/missing.bin"), max_tokens=1)
        with self.assertRaises(FileNotFoundError):
            with bai.BareMetalSession(model=Path("/definitely/missing.bin")):
                pass

        fd, script = tempfile.mkstemp(suffix=".sh")
        os.close(fd)
        try:
            with open(script, "w") as f:
                f.write("#!/bin/sh\nsleep 30\n")
            os.chmod(script, 0o755)
            vm = bai.BareMetalSession(smp=1, timeout=0.5)
            vm.qemu_bin = script
            with self.assertRaises(TimeoutError):
                vm.__enter__()
            self.assertIsNotNone(vm.proc)
            self.assertIsNotNone(vm.proc.poll(), "timed-out QEMU must be reaped, not left running")
            self.assertNotEqual(vm.close(), 0)
        finally:
            if os.path.exists(script):
                os.unlink(script)

    def test_turn_timeout_refuses_session_reuse(self):
        with bai.BareMetalSession(smp=self.smp) as vm:
            vm.timeout = 0
            with self.assertRaises(TimeoutError):
                vm.ask("Tell me a story.")
            self.assertIsNotNone(vm.proc.poll(), "Timed-out QEMU should be reaped")
            with self.assertRaisesRegex(RuntimeError, "lost synchronization"):
                vm.ask("Do not consume output left over from the previous turn.")

    @unittest.skipUnless(
        os.environ.get("BARE_METAL_SLOW"),
        "set BARE_METAL_SLOW=1 to run the 2048-token map-reduce test",
    )
    def test_13_map_reduce_above_default_ctx(self):
        text = "\n".join(
            f"[2026-11-30T09:{i:02d}:00Z] INFO worker-{i % 4} heartbeat ok payload=" + "x" * 620
            for i in range(16)
        )
        text = f"FIRST_MARKER=alpha-991\n{text}\nLAST_MARKER=omega-442"
        with bai.BareMetalSession(smp=self.smp, max_tokens=128, ctx=2048) as vm:
            res = vm.analyze_text(
                text,
                "What are the exact values of FIRST_MARKER and LAST_MARKER? Answer briefly.",
            )
        self.assertGreaterEqual(res.chunks, 13)
        self.assertTrue(res.map_reduce)
        self.assertGreaterEqual(res.groups, 2)
        self.assertEqual(res.context_resets, 0)
        self.assertIn("alpha-991", res.reply)
        self.assertIn("omega-442", res.reply)

    def test_14_cli_empty_input_errors(self):
        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "ask"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("error:", proc.stderr)

        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "triage"],
            input="",
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("error:", proc.stderr)

        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "triage", "--file", "/definitely/missing.log"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("cannot read --file", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
