# Device printf on Intel — research and design (2026-12-10)

Two independent research passes (web sources read 2026-12-10; unverified items marked CLAIMED) on the one documented
limitation of milestone 2b: `vprintf` reaches the host as a flag bit, but its TEXT is not reproduced.

## What others do (as of Dec 2026)

| Project | Mechanism | Byte-exact vs NVIDIA? |
|---|---|---|
| chipStar (`llvm_passes/HipPrintf.cpp`) | rewrites to OpenCL `printf` (constant-space format, runtime `%s` as `%c` loops); source notes IGC rejects `SPV_EXT_relaxed_printf_string_address_space` at load | no (vendor formatter) |
| ZLUDA (master `zluda_ptx_impl.cpp`) | prints the format string only; PR #211 (2024) arg support apparently lost in the rewrite | no |
| SYCLomatic / DPC++ | `sycl::stream` / experimental printf -> OpenCL printf, runtime buffer printed after the kernel | no |
| AMD clang `-mprintf-kind=buffered` (D150427) | device buffer, format strings replaced by IDs (`llvm.printf.fmts`), host formats | design B in production |
| Intel compute-runtime (`print_formatter.cpp`) | device buffer (4 MiB on Iris Xe), host formats through the platform C library after the kernel | no on Windows (MSVC CRT) |
| Vulkan `NonSemantic.DebugPrintf`, Mesa NIR | buffer + format table; Vulkan-only / rusticl status unverified | n/a |
| SCALE | not publicly documented (UNVERIFIED) | ? |

Platform facts that decide it: Iris Xe has no fp64 (IGC fp64 emulation is Linux-only, dev-only); OpenCL printf needs
literal (constant) format strings and cannot take runtime `%s` pointers; the relaxed-address-space extension is a
2022 draft, half-done in llvm-spirv (issue #2583) and unconfirmed in IGC; Intel/Windows formatting differs from glibc
(`%p`, nan/inf spellings, CLAIMED); CUDA's printf FIFO is circular (~1 MB, `cudaLimitPrintfFifoSize`), unordered
across threads, flushed at sync points, max 32 arguments.

## Decision: design B (own device buffer + own host formatter)

Both passes recommend it independently; it is the only route that can be byte-exact against the RTX 8000.

* Translate time: every `$str` format string gets an ID (table embedded with the module, keyed to the module hash);
  each `vprintf` site's packed-argument layout is computed from the PTX stores into its local buffer.
* Hidden argument: the existing `__bca_abort` grows into `{u32 flags; u32 cursor; u32 capacity; u32 dropped; u8 data[]}`
  (32-bit atomics only — 64-bit global atomics unconfirmed on Gen12LP).
* Device, per call: `off = atomic add cursor, rec`; if it fits, write `{fmtId, rec, linear block, tid<<8|seq}` +
  the raw CUDA argument bytes + bounded copies (<=256 B) of runtime `%s` strings; else `atomic add dropped`.
* No fp64 instructions anywhere: PTX widens printf floats with `cvt.f64.f32`; lower it as an exact integer bit
  conversion (rebias exponent, shift mantissa, denormal/inf/nan). **This also matters beyond printf: any `fpext` to
  double in a module adds the Float64 capability, which Iris Xe cannot load.**
* Host, after each kernel's completion: read records, sort by (block, thread, seq), format with a glibc-compatible
  formatter (`d i u o x X c s f F e E g G a A p %`, flags, width/precision incl. `*`, `hh h l ll z t j`; glibc
  `snprintf` per specifier on Linux, a bundled exact formatter such as musl `fmt_fp` on Windows — never the MSVC CRT),
  one stdout path, one warning line if records were dropped (CUDA overwrites instead — a documented difference).

## Verification plan (byte-for-byte vs the RTX 8000)

Reference: printf corpus on the RTX 8000 (Linux), `cudaDeviceSynchronize` after each kernel, stdout captured.
Single-thread kernels compared exactly (inf/nan/-0/denormals, `%g`/`%a` rounding, width/precision extremes, `%c` 0,
`%s` NULL, every length modifier, 32-argument calls); multi-thread kernels compared as sorted line sets plus run-to-run
determinism of our order; `%p` values masked; overflow with a small capacity; printf-then-trap keeps both text and the
abort flag; matrix Linux/Windows x OpenCL/Level Zero. Risks: Windows TDR (~2 s) under heavy printf contention.

Sources: chipStar HipPrintf.cpp and IWOCL 2026 slides; ZLUDA PR #211 and zluda_ptx_impl.cpp; DPCT1015; LLVM D150427
and AMDGPUEmitPrintf; Intel compute-runtime print_formatter.{h,cpp}, printf_handler.cpp, FAQ; SPIR-V registry
(SPV_EXT_relaxed_printf_string_address_space, NonSemantic.DebugPrintf); LLVM PR #160245 (Sept 2025); SPIRV-LLVM-
Translator issue #2583; Mesa MR 28789; CUDA Programming Guide "Formatted Output" (quoted copies; current page not
opened — CLAIMED).

## Reference findings (RTX 8000, CUDA 13.0, 2026-12-10) — the target is NVIDIA's formatter, not glibc's

Corpus `cuda/pf_kernels.cu` -> `fixtures/pf/pf_kernels.ptx`; NVIDIA's own output captured by `tools/pf_ab.py run
--backend cuda` (stdout of the process at the sync point): `evidence/pf_ref_rtx8000_20261210.txt`. Observed:
* `%.*f` is NOT supported: printed literally as `%.*f`, consuming no argument; `%*d` works.
* `printf("... %hd %hhd %hu %c%c%c\n", ...)` with 'C','U','D' prints `CUs`: nvcc packed six 4-byte slots correctly
  ({-42, -1, 10240, 67} then {85, 68}), but the third `%c` printed 's' (115) — the first byte of that call's format
  string. NVIDIA's host formatter mis-sizes this record (the hh/h length modifiers are the likely trigger) and reads
  past the arguments into the format text that follows them in its own record. To be byte-exact we must reproduce
  NVIDIA's record walk, so the quirks are characterised empirically (one variable per probe) before the host
  formatter is written. Everything else matched glibc conventions: `inf/-inf/nan`, `-0.000000e+00`, `%g` of a float
  subnormal widened to double (`9.99995e-41`), `%a` as `0x1.921fb6p+1` (trailing zeros trimmed), `%A` upper-case.
* Multi-thread output (3 blocks x 4 threads) arrived block 0, 2, 1 — order across blocks is unspecified, so the
  multi-thread comparison is a sorted line set.

## The `hh` quirk, characterised and NOT reproduced (decision 2026-12-10)

Probes (`cuda/pf_probe_hh.cu`, RTX 8000): NVIDIA's device vprintf sizes `hh` conversions as 0 bytes, so the record is
short; its host formatter then prints bytes of the call's own format string as argument data. Outputs:
`A %hhd %x %x %x` -> `... 68252041` ("A %h"); `C %hhd %hhd %x %x` -> `... 68252043 20646868`; `L`/`M`/`N` show the
reads past the copied bytes advancing through the format string with no consistent layout (8-byte strides, and in
`N %hhd %hhd %lx %lx` even the 2nd `hhd` reads 17). This is an NVIDIA bug producing garbage; Bare CUDA Arc prints the
values actually passed for `hh` formats (documented difference) and is byte-exact with NVIDIA for every other format.
Host formatter `tools/bca_printf.py` reproduces NVIDIA on all captured non-`hh` lines (ints/longs/flags/width, `%f %e
%g %G` incl. inf/-inf/nan/-0/float subnormals, `%a %A %.2a`, `%s` width/precision/empty, `%*d`, literal `%.*f`).
