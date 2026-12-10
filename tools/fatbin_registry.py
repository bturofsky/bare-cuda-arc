#!/usr/bin/env python3
"""Bare CUDA Arc — AOT registry for the CUDA runtime path: every fatbin embedded in an ELF binary (program or shared
library, e.g. llama.cpp's libggml-cuda.so) -> its PTX -> one SPIR-V module, keyed by sha256 of the EXACT fatbin bytes
that nvcc's host code passes to __cudaRegisterFatBinary (libcudart_arc -> cuModuleLoadData hashes the same bytes).

  python3 tools/fatbin_registry.py extract BINARY OUTDIR [--ptx-from DIR]   # OUTDIR/fb<N>.ptx + fatbins.json
    (compressed PTX entries: DIR holds `cuobjdump -xptx all BINARY` output, matched by exact uncompressed size)
  python3 tools/fatbin_registry.py build OUTDIR --llvm-bin DIR      # OUTDIR/fb<N>.spv + OUTDIR/registry.txt

Registry line: <sha256> <fbN.spv> [@native=fbN.<device>.bin] <kernel>=<bca-abi> ...
  --per-kernel: <sha256> fbN @perkernel [@native=<device>] <kernel>=<bca-abi> ... with fbN/k<i>.spv (+ k<i>.<device>.bin),
  i = the kernel's position among the line's kernel tokens; the driver builds a kernel on its first lookup.
  --jobs J: parallel translation / compilation (default: half the cores).  (the translator's own `; bca-abi`
launch ABI line; `--ocloc PATH [--device tgllp]` adds precompiled Intel GPU machine code per module).
A kernel the translator refuses (exit 2: a named unsupported feature) is left out of its module and listed as
`name=!reason`: the driver refuses that lookup loudly; the module's other kernels load. A module whose kernels ALL fail,
or any other failure (invalid IR, spirv-val), gets no registry line.

Fatbin container (as laid out by nvcc; header fields read by position): file header {u32 magic 0xBA55ED50, u16 version,
u16 header_size, u64 payload_size}; then entries {u16 kind (1 = PTX, 2 = ELF/SASS), u16, u32 header_size,
u64 payload_size, ..., u32 arch @28, ..., u64 flags @40, ..., u64 uncompressed_size @56}, payload after the entry
header. Compressed entries (flag 0x2000) are refused, not guessed at."""
import hashlib, json, os, re, struct, subprocess, sys, tempfile

MAGIC = 0xBA55ED50


def elf_section(path, want):
    b = open(path, "rb").read()
    assert b[:4] == b"\x7fELF" and b[4] == 2, "64-bit ELF only"
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    for s in secs:
        name = b[stro + s[0]: b.index(b"\0", stro + s[0])].decode()
        if name == want:
            return b[s[4]: s[4] + s[5]]
    raise SystemExit(f"{path}: no {want} section")


def fatbins(sec):
    off = 0
    while off + 16 <= len(sec):
        magic, ver, hsz, psz = struct.unpack_from("<IHHQ", sec, off)
        if magic != MAGIC:                                   # alignment padding between fatbins
            off += 8
            continue
        yield off, sec[off: off + hsz + psz], hsz
        off += hsz + psz


def entry_offsets(fb, hsz):
    o = hsz
    while o + 64 <= len(fb):
        _, _, ehsz, psz = struct.unpack_from("<HHIQ", fb, o)
        if ehsz == 0:
            break
        yield o
        o += ehsz + psz


def ptx_entries(fb, hsz):
    o = hsz
    while o + 64 <= len(fb):
        kind, _, ehsz, psz = struct.unpack_from("<HHIQ", fb, o)
        if ehsz == 0:
            break
        arch, = struct.unpack_from("<I", fb, o + 28)
        flags, = struct.unpack_from("<Q", fb, o + 40)
        payload = fb[o + ehsz: o + ehsz + psz]
        yield kind, arch, flags, payload
        o += ehsz + psz


def extract(binary, outdir, ptx_from=None):
    os.makedirs(outdir, exist_ok=True)
    sec = elf_section(binary, ".nv_fatbin")
    recs = []
    by_size = {}
    for f in sorted(os.listdir(ptx_from)) if ptx_from else []:
        if f.endswith(".ptx"):
            by_size.setdefault(os.path.getsize(os.path.join(ptx_from, f)), []).append(os.path.join(ptx_from, f))
    for n, (off, fb, hsz) in enumerate(fatbins(sec)):
        ptx = [(a, f, p) for k, a, f, p in ptx_entries(fb, hsz) if k == 1]
        rec = {"n": n, "offset": off, "bytes": len(fb), "sha256": hashlib.sha256(fb).hexdigest(), "ptx": None}
        if not ptx:
            rec["error"] = "no PTX entry (SASS only)"
        else:
            arch, flags, payload = max(ptx, key=lambda t: t[0])
            if flags & 0x2000:
                # compressed (nvcc's default): take the PTX that NVIDIA's cuobjdump extracted for THIS fatbin index
                # (`cuobjdump -xptx all BINARY` names them <binary>.<n>.sm_<arch>.ptx, n = 0-based fatbin index) and
                # accept it only if its length matches the entry's recorded uncompressed size (header u64 @56)
                usz, = struct.unpack_from("<Q", fb, [o for o in entry_offsets(fb, hsz) if struct.unpack_from("<H", fb, o)[0] == 1][-1] + 56)
                # cuobjdump does NOT number fatbins in section order (measured on libggml-cuda: index-matched sizes
                # disagreed for 138/139), so match by the entry's uncompressed size; several files of that size are
                # accepted only if byte-identical, otherwise the module is refused as ambiguous
                cands = by_size.get(usz - 1, []) if ptx_from else []
                cand = cands[0] if cands and all(open(c, "rb").read() == open(cands[0], "rb").read() for c in cands[1:]) else None
                if cands and cand is None:
                    rec["error"] = f"{len(cands)} different cuobjdump PTX files share size {usz - 1}: ambiguous"
                if "error" in rec:
                    pass
                elif not cand:
                    rec["error"] = f"compressed PTX entry (flags {flags:#x}) and no cuobjdump PTX given"
                else:
                    text = open(cand, "rb").read()
                    if len(text) + 1 != usz:
                        rec["error"] = f"cuobjdump PTX {len(text)} B does not match the entry's uncompressed size {usz}"
                    else:
                        p = os.path.join(outdir, f"fb{n}.ptx"); open(p, "wb").write(text)
                        rec.update(ptx=os.path.basename(p), arch=arch, source="cuobjdump " + os.path.basename(cand) + " (size-matched)")
            else:
                text = payload.split(b"\0", 1)[0]
                p = os.path.join(outdir, f"fb{n}.ptx")
                open(p, "wb").write(text)
                rec.update(ptx=os.path.basename(p), arch=arch)
        recs.append(rec)
    json.dump({"binary": os.path.abspath(binary), "fatbins": recs}, open(os.path.join(outdir, "fatbins.json"), "w"), indent=1)
    print(f"{len(recs)} fatbins, {sum(1 for r in recs if r['ptx'])} with PTX, errors: "
          f"{sorted({r['error'] for r in recs if 'error' in r})}")


def shared_writable_globals(text, kernels):
    """Uninitialised module-scope .global variables referenced by 2+ kernels: per-kernel modules would give each kernel
    its own copy, so such a module must stay whole."""
    names = [m.group(1) for m in re.finditer(r"^\s*(?:\.visible |\.weak )?\.global [^=;]*?([\w$]+)(?:\[\d*\])?;", text, re.M)]
    if not names:
        return []
    starts = [text.index(f".entry {k}(") for k in kernels]
    bodies = [text[a: (sorted(x for x in starts if x > a) or [len(text)])[0]] for a in starts]
    return [n for n in names if sum(1 for b in bodies if re.search(r"\b" + re.escape(n) + r"\b", b)) >= 2]


def run_steps(steps):
    for s in steps:
        p = subprocess.run(s[0], capture_output=True, text=True, env=s[1] if len(s) > 1 else None)
        if p.returncode != 0:
            return f"{os.path.basename(s[0][0])}: {(p.stderr or p.stdout).strip()[:200]}"
    return None


def build(outdir, llvm_bin, spirv_max, root, ocloc=None, device="tgllp", per_kernel=False, jobs=None):
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=jobs or max(1, (os.cpu_count() or 2) // 2))
    ocl_env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(os.path.dirname(os.path.dirname(ocloc)), "lib/x86_64-linux-gnu")) if ocloc else None
    meta = json.load(open(os.path.join(outdir, "fatbins.json")))
    tr = os.path.join(root, "translator/ptx2llvm.bin")
    spvi = os.path.join(root, "build/spv_interface")
    lines, failed, partial = [], [], []
    for r in meta["fatbins"]:
        if not r["ptx"]:
            failed.append((r["n"], r.get("error"))); continue
        ptxp = os.path.join(outdir, r["ptx"])
        text = open(ptxp).read()
        kernels = re.findall(r"\.entry\s+([\w$]+)\s*\(", text)
        with tempfile.TemporaryDirectory() as t:
            lls, abis, err, refused_k, kfiles = [], [], None, [], []
            results = list(pool.map(lambda k: subprocess.run([tr, ptxp, k], capture_output=True, text=True), kernels))
            for k, p in zip(kernels, results):
                if p.returncode == 2:
                    # an honest per-kernel refusal (unsupported feature, named): the module is built from the other
                    # kernels and the registry marks this one `name=!reason`, so looking it up fails loudly at run time
                    why = re.sub(r"[^A-Za-z0-9_.%-]+", "_", p.stderr.strip().replace("ptx2llvm: honesty hard-fail: ", ""))[:120]
                    abis.append(f"{k}=!{why}"); refused_k.append((k, p.stderr.strip()[:200])); continue
                if p.returncode != 0:
                    err = f"{k}: {p.stderr.strip()[:200]}"; break
                abi = next((l for l in p.stdout.splitlines() if l.startswith("; bca-abi ")), None)
                if not abi:
                    err = f"{k}: translator emitted no bca-abi line"; break
                _, _, name, sig = abi.split(" ", 3)
                abis.append(f"{name}={sig}")
                f = os.path.join(t, f"k{len(lls)}.ll"); open(f, "w").write(p.stdout); lls.append(f)
                kfiles.append((len(abis) - 1, f))                 # file index = position among ALL kernel tokens
            if err is None and not kernels:
                err = "no kernels"
            if err is None and not lls:
                err = "every kernel refused: " + "; ".join(f"{k}: {e}" for k, e in refused_k)[:300]
            shared = shared_writable_globals(text, kernels) if (per_kernel and err is None and lls) else []
            pk = per_kernel and err is None and lls and not shared
            if pk:
                # one SPIR-V (+ native binary) per kernel, built in parallel; the driver builds a kernel on first lookup
                d = os.path.join(outdir, f"fb{r['n']}"); os.makedirs(d, exist_ok=True)
                def one(item):
                    i, ll = item
                    spv1, bc = os.path.join(d, f"k{i}.spv"), ll + ".bc"
                    steps = [([os.path.join(llvm_bin, "opt"), "-O2", "-vectorize-slp=false", "-vectorize-loops=false", "-o", bc, ll],),
                             (["llvm-spirv", f"--spirv-max-version={spirv_max}", "--spirv-ext=+SPV_INTEL_subgroups", bc, "-o", spv1],),
                             ([spvi, spv1, spv1],), (["spirv-val", "--target-env", f"spv{spirv_max}", spv1],)]
                    if ocloc:
                        steps.append(([ocloc, "compile", "-spirv_input", "-file", spv1, "-device", device, "-output",
                                       os.path.join(d, f"k{i}.{device}"), "-output_no_suffix", "-q"], ocl_env))
                    e = run_steps(steps)
                    return f"k{i}: {e}" if e else None
                errs = [e for e in pool.map(one, kfiles) if e]
                if errs:
                    err = errs[0]
                if err is None:
                    lines.append(f"{r['sha256']} fb{r['n']} @perkernel " + (f"@native={device} " if ocloc else "") + " ".join(abis))
                    for k, e in refused_k:
                        partial.append((r["n"], k, e))
                else:
                    failed.append((r["n"], err))
                continue
            if shared:
                print(f"  fb{r['n']}: kept whole (writable globals shared between kernels: {shared[:3]})")
            if err is None:
                spv = os.path.join(outdir, f"fb{r['n']}.spv")
                steps = [[os.path.join(llvm_bin, "llvm-link"), "-S", *lls, "-o", os.path.join(t, "m.ll")],
                         [os.path.join(llvm_bin, "opt"), "-O2", "-vectorize-slp=false", "-vectorize-loops=false",
                          "-o", os.path.join(t, "m.bc"), os.path.join(t, "m.ll")],
                         ["llvm-spirv", f"--spirv-max-version={spirv_max}", "--spirv-ext=+SPV_INTEL_subgroups",
                          os.path.join(t, "m.bc"), "-o", spv],
                         [spvi, spv, spv],
                         ["spirv-val", "--target-env", f"spv{spirv_max}", spv]]
                for s in steps:
                    p = subprocess.run(s, capture_output=True, text=True)
                    if p.returncode != 0:
                        err = f"{os.path.basename(s[0])}: {(p.stderr or p.stdout).strip()[:200]}"; break
            native = ""
            if err is None and ocloc:
                # precompiled Iris Xe machine code (Intel's offline compiler, MIT): loaded first by the Level Zero
                # backend; the SPIR-V stays as the fallback if the installed driver rejects the binary
                base = os.path.join(outdir, f"fb{r['n']}.{device}")
                env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(os.path.dirname(os.path.dirname(ocloc)), "lib/x86_64-linux-gnu"))
                p = subprocess.run([ocloc, "compile", "-spirv_input", "-file", spv, "-device", device, "-output", base,
                                    "-output_no_suffix", "-q"], capture_output=True, text=True, env=env)
                if p.returncode != 0 or not os.path.exists(base + ".bin"):
                    err = f"ocloc ({device}): {(p.stderr or p.stdout).strip()[:200]}"
                else:
                    native = f"@native={os.path.basename(base)}.bin "
            if err is None:
                lines.append(f"{r['sha256']} fb{r['n']}.spv " + native + " ".join(abis))
                for k, e in refused_k:
                    partial.append((r["n"], k, e))
            else:
                failed.append((r["n"], err))
    open(os.path.join(outdir, "registry.txt"), "w").write("".join(l + "\n" for l in lines))
    json.dump([{"n": n, "error": e} for n, e in failed], open(os.path.join(outdir, "refused.json"), "w"), indent=1)
    json.dump([{"n": n, "kernel": k, "error": e} for n, k, e in partial], open(os.path.join(outdir, "refused_kernels.json"), "w"), indent=1)
    if partial:
        print(f"kernels refused inside built modules: {len(partial)} (refused_kernels.json; a lookup fails loudly)")
    print(f"registry: {len(lines)} modules; refused: {len(failed)} (all reasons: refused.json)")
    for n, e in failed[:20]:
        print(f"  fb{n}: {e}")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if a[:1] == ["extract"]:
        extract(a[1], a[2], a[a.index("--ptx-from") + 1] if "--ptx-from" in a else None)
    elif a[:1] == ["build"]:
        lb = a[a.index("--llvm-bin") + 1] if "--llvm-bin" in a else "/opt/homebrew/opt/llvm/bin"
        sm = os.environ.get("SPIRV_MAX") or [l.split("=")[1].strip() for l in open(os.path.join(root, "targets/iris-xe.mk"))
                                              if l.startswith("TARGET_SPIRV_MAX")][0]
        oc = a[a.index("--ocloc") + 1] if "--ocloc" in a else None
        dv = a[a.index("--device") + 1] if "--device" in a else "tgllp"
        jb = int(a[a.index("--jobs") + 1]) if "--jobs" in a else None
        sys.exit(build(a[1], lb, sm, root, oc, dv, "--per-kernel" in a, jb))
    else:
        print(__doc__); sys.exit(2)
