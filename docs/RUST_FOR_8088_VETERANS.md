# Rust for 8088 & x86-64 Assembly Veterans

If you wrote 8088 assembly 40 years ago (and understand modern x86-64 NASM like `shared/matmul.asm` and `02-baremetal-os/kernel.asm`), you already understand the hardest 80% of Rust.

Most tutorials teach Rust to Python or JavaScript programmers, spending chapters explaining what a stack frame, a pointer, or a fixed-size integer is. You already know all of that. Here is the direct translation from **8088 / x86-64 Assembly** to **Rust**.

---

## 1. Registers & Data Types (1-to-1 Hardware Mapping)

In assembly, you think in byte widths (`db`, `dw`, `dd`, `dq`). Rust names every type by its exact hardware bit width:

| 8088 ASM | x86-64 NASM | Rust Type | What It Is in Hardware |
| :--- | :--- | :--- | :--- |
| `AL` / `db` | `al` / `uint8` | `u8` / `i8` | 8-bit unsigned / signed byte (`0..255` or `-128..127`) |
| `AX` / `dw` | `ax` / `uint16` | `u16` / `i16` | 16-bit word |
| `DX:AX` | `eax` / `uint32` | `u32` / `i32` | 32-bit dword |
| — | `rax` / `uint64` | `u64` / `i64` | 64-bit qword |
| `SI` / `DI` | `rsi` / `rdi` | `usize` | Pointer-sized unsigned integer (`64-bit` on x86-64/ARM64) |
| — | `xmm0` (`dd`) | `f32` | 32-bit IEEE-754 float |
| — | `xmm0` (`dq`) | `f64` | 64-bit IEEE-754 double |

---

## 2. Why Rust Exists: The Two Bugs From `llm.asm` That Rust Prevents at Compile Time

Look at two real bugs we found in `llm.asm`:

### Bug 1: The Off-By-Base Pointer Overlap (`DEVLOG_Q4_0.md`)
In assembly, a buffer is just a naked 64-bit address in `rdi`, and you pass its length separately in `rsi` (or worse, compute `mod_end = size` instead of `addr + size`). If you get the length or end address wrong, you silently overwrite the model weights and print `!!!!!!!!`.

**How Rust fixes it (`&[u8]` and `&mut [u8]` — "Fat Pointers"):**
In Rust, a slice `&[u8]` (read-only) or `&mut [u8]` (read-write) is a **2-register pair (`ptr` in `rdi`, `len` in `rsi`)** that travel glued together:
```rust
fn parse_header(buf: &[u8]) -> u32 {
    // At the assembly level:
    //   rdi = buf.as_ptr()
    //   rsi = buf.len()
    // If you index buf[0..4], the compiler checks rsi >= 4 (or optimizes the check
    // away completely if it can prove rsi >= 4 at compile time!).
    u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
}
```
Zero heap allocation, zero garbage collector—just `rdi` + `rsi` managed together so `ptr` and `len` can never get out of sync.

### Bug 2: Two SMP Cores Touching the Same Scratch Buffer (`q8_xq` in `matmul.asm`)
In `shared/matmul.asm`, `q8_xq` is a global `.bss` buffer. If two threads call `quantize_x_q8_0` at the same time, they silently overwrite each other's bytes.

**How Rust fixes it ("Ownership & Borrowing"):**
Rust has one golden compile-time rule for memory references:
- You can have **any number of read-only pointers (`&T`)** to a piece of memory across 64 CPU cores simultaneously (just like your read-only `.asmbin` model weights `W`).
- OR you can have **exactly ONE mutable pointer (`&mut T`)** to a piece of memory at a time (like a thread's private output slice `out[r0..r1]`).
- To split an output vector `out` across 4 SMP cores safely in Rust, you call `out.split_at_mut(mid)`: the compiler proves the two halves `[0..mid)` and `[mid..M)` **do not overlap by a single byte**, and lets multiple cores write to them in parallel with zero locks!

---

## 3. Calling Your NASM Assembly From Rust (And Vice Versa)

Rust speaks the exact same **System V AMD64 ABI** (`rdi, rsi, rdx, rcx, r8, r9`, return in `rax` / `xmm0`, 16-byte aligned `rsp`) as C and NASM.

### Calling NASM (`matmul_q8_0_range`) from Rust:
```rust
extern "C" {
    fn matmul_q8_0_range(
        w: *const u8,      // rdi
        x: *const f32,     // rsi
        out: *mut f32,     // rdx
        k: u64,            // rcx
        r0: u64,           // r8
        r1: u64,           // r9
    );
}
```

### Calling Rust (`rust_kernel_main`) from NASM (`boot.asm`):
```rust
#![no_std] // <-- Tells Rust: "No OS, no libc, no heap—compile to pure bare-metal machine code!"

#[no_mangle]
pub extern "C" fn rust_kernel_main(mb_magic: u32, mb_info_phys: u64) {
    // mb_magic arrives in edi, mb_info_phys arrives in rsi!
}
```

---

## 4. Async Concurrency in `unllm-host` (`tokio::select!` for `Cortheon-Lite` Early Abort)

In Track A (`crates/unllm-host`), we run on Linux/macOS and want to fire **4 parallel solving requests** across your 3 machines over Tailscale, and **cancel the slower ones the instant 2 scripts agree on the verified answer**.

In C or assembly, writing a non-blocking epoll state machine that races 4 HTTP streams and 4 `bwrap` sandbox processes and cleanly aborts the losers takes ~1,500 lines of bug-prone callback code.

In Rust with `tokio`, it is ~25 lines of readable code that compiles down to a single state-machine struct on the stack:
```rust
// Fire B=4 candidate streams concurrently across your Tailscale fleet
let mut tasks = FuturesUnordered::new();
for (slot_id, endpoint) in fleet_endpoints.iter().enumerate() {
    tasks.push(solve_and_verify_in_sandbox(slot_id, endpoint, prompt));
}

// Stream results as each machine finishes; abort remaining tasks as soon as 2 agree!
while let Some(result) = tasks.next().await {
    if let Ok(verified_answer) = result {
        *votes.entry(verified_answer.clone()).or_insert(0) += 1;
        if votes[&verified_answer] >= 2 {
            // Dropping `tasks` immediately closes the TCP sockets to the slower machines!
            return Ok(verified_answer);
        }
    }
}
```
When `tasks` goes out of scope on `return`, Rust's deterministic destructor (`Drop`) immediately closes the remaining HTTP sockets and reaps any running child sandboxes—zero leaked file descriptors, zero orphan processes!
