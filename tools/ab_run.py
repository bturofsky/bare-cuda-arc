#!/usr/bin/env python3
"""Bare CUDA Arc — bitwise A/B against NVIDIA: the SAME PTX and the SAME inputs on an NVIDIA GPU (CUDA driver API,
the PTX itself, via libcuda) and on an Intel OpenCL device (the translated SPIR-V), compared word for word.

  python tools/ab_run.py run --backend cuda   --out nv.json         # on the NVIDIA host (e.g. RTX 8000)
  python tools/ab_run.py run --backend opencl --device gpu|cpu --out intel.json
  python tools/ab_run.py compare nv.json intel.json                # exit 0 only if every case is bitwise equal
  python tools/ab_run.py verify intel.json --against evidence/ab_rtx8000_20261210.json   # sha256 vs a record

Inputs are generated deterministically from per-case seeds (non-integer random floats, so rounding and evaluation
order would show), so both sides compute on identical bits. Each case records sha256 of the raw output bytes.
"""
import ctypes as C, hashlib, json, os, random, struct, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
F32 = lambda x: C.c_float(x).value


def rf(n, seed, lo=-100.0, hi=100.0):
    r = random.Random(seed)
    return [F32(r.uniform(lo, hi)) for _ in range(n)]


# case: name, ptx file, kernel, spv module, args, grid, block. Args: ('in', 'f32'|'u32', data) | ('out', type, n)
# | ('inout', type, data) | ('i32', v) | ('f32', v). Outputs = every out/inout buffer, in order.
def cases():
    S = "fixtures/suites/"
    n = 1_000_003
    return [
        ("vectorAdd_1M", "fixtures/vectorAdd.ptx", "_Z9vectorAddPKfS0_Pfi", "vectorAdd.spv",
         [("in", "f32", rf(n, 1)), ("in", "f32", rf(n, 2)), ("out", "f32", n), ("i32", n)], (n + 255) // 256, 256),
        ("scale", S + "vectorAdd_scale.ptx", "_Z5scalePffi", "multi.spv",
         [("inout", "f32", rf(4096, 3)), ("f32", F32(1.7071)), ("i32", 4096)], 16, 256),
        ("scaleLoop", S + "scaleLoop.ptx", "_Z9scaleLoopPffi", "scaleLoop.spv",
         [("inout", "f32", rf(4096, 4)), ("f32", F32(-0.3333)), ("i32", 4096)], 4, 256),
        ("blockSum", S + "blockSum.ptx", "_Z8blockSumPPfS_i", "blockSum.spv",
         [("out", "f32", 1), ("in", "f32", rf(256, 5)), ("i32", 256)], 1, 256),
        ("atomicCount", S + "atomicCount.ptx", "_Z11atomicCountPi", "atomicCount.spv",
         [("inout", "u32", [0])], 4, 32),
        ("dualSum", S + "dualSum.ptx", "_Z7dualSumPf00", "dualSum.spv",
         [("inout", "f32", [0.0, 0.0]), ("in", "f32", rf(64, 6))], 1, 64),
        ("warpSum", S + "shfl_reduce.ptx", "_Z7warpSumPfS_i", "warpSum.spv",
         [("out", "f32", 1024), ("in", "f32", rf(1024, 7)), ("i32", 1024)], 4, 256),
        ("warpScan", S + "shfl_reduce.ptx", "_Z8warpScanPfS_i", "warpScan.spv",
         [("out", "f32", 1024), ("in", "f32", rf(1024, 8)), ("i32", 1024)], 4, 256),
        ("sel64Off", S + "shfl_reduce.ptx", "_Z7sel64OffPfS_i", "sel64Off.spv",
         [("out", "f32", 1024), ("in", "f32", rf(1024, 9)), ("i32", 600)], 4, 256),
        ("shflTest", S + "shfl_sel.ptx", "_Z8shflTestPfS_i", "shflTest.spv",
         [("out", "f32", 1024), ("in", "f32", rf(1024, 10)), ("i32", 1024)], 4, 256),
        ("selpTest", S + "shfl_sel.ptx", "_Z8selpTestPfS_i", "selpTest.spv",
         [("out", "f32", 1024), ("in", "f32", rf(1024, 11)), ("i32", 700)], 4, 256),
        ("sgemm_512", S + "sgemm.ptx", "sgemm", "sgemm.spv",
         [("in", "f32", rf(512 * 512, 12, -1.0, 1.0)), ("in", "f32", rf(512 * 512, 13, -1.0, 1.0)),
          ("out", "f32", 512 * 512), ("i32", 512)], (512 // 16) ** 2, 256),
    ]


def to_bytes(kind, vals):
    return struct.pack(f"<{len(vals)}{'f' if kind == 'f32' else 'I'}", *vals)


# ----------------------------------------------------------------------------------------------- NVIDIA (libcuda)
def nv_normalise(ptx):
    """Make the reference PTX loadable on the NVIDIA host WITHOUT changing semantics (recorded in the result):
    - cuobjdump text-dump headers before `.version` are dropped (pure PTX for the JIT);
    - `.target sm_XX` above the device's arch -> the device's arch (the instructions used exist on sm_75);
    - pre-Volta `shfl.<mode>.b32 d, a, b, c;` -> `shfl.sync.<mode>.b32 d, a, b, c, 0xffffffff;` (full warp: identical
      when all 32 lanes are active, which every case launches);
    - add.s64 with a 32-bit register that only holds an immediate -> the immediate (hand-authored fixture);
    - .reg %x<N> widened to cover every register index actually used (hand-authored fixture);
    - `shfl.sync.<mode>.b32` with no membermask -> membermask 0xffffffff."""
    import re
    v = ptx.find(".version")                       # cuobjdump text dumps carry "Fatbin elf code:" headers first
    if v > 0:
        ptx = ptx[v:]
    out = re.sub(r"\.target\s+sm_\d+", ".target sm_75", ptx)
    def fix(m):
        mode, ops = m.group(1), m.group(2).strip()
        if m.group(0).startswith("shfl.sync") and ops.count(",") >= 4:
            return m.group(0)
        return f"shfl.sync.{mode}.b32 {ops}, 0xffffffff;"
    out = re.sub(r"shfl(?:\.sync)?\.(up|down|bfly|idx)\.b32\s+([^;]+);", fix, out)
    # hand-authored fixtures may add a 32-bit register to a 64-bit one (not legal PTX); when that register only
    # ever holds an immediate (mov.u32 %rN, IMM), substitute the immediate — same value, valid PTX.
    imms = dict(re.findall(r"mov\.u32\s+(%r\d+),\s*(\d+);", out))
    def fix64(m):
        regs = [x.strip() for x in m.group(2).split(",")]
        regs = [imms.get(x, x) if x.startswith("%r") and not x.startswith("%rd") else x for x in regs]
        return f"{m.group(1)} {', '.join(regs)};"
    out = re.sub(r"(add\.s64)\s+([^;]+);", fix64, out)
    # hand-authored fixtures may use a register beyond its .reg %x<N> declaration: widen N to cover every use
    def widen(m):
        typ, pre, n = m.group(1), m.group(2), int(m.group(3))
        used = [int(k) for k in re.findall(re.escape(pre) + r"(\d+)\b", out)]
        return f".reg {typ} {pre}<{max([n] + [u + 1 for u in used])}>;"
    out = re.sub(r"\.reg\s+(\.\w+)\s+(%[a-z]+)<(\d+)>;", widen, out)
    return out


class Cuda:
    def __init__(self):
        L = self.L = C.CDLL("libcuda.so.1")
        u64, vp = C.c_uint64, C.c_void_p
        self.sig = {"cuInit": [C.c_uint], "cuDeviceGet": [C.POINTER(C.c_int), C.c_int],
                    "cuDeviceGetName": [C.c_char_p, C.c_int, C.c_int],
                    "cuDevicePrimaryCtxRetain": [C.POINTER(vp), C.c_int], "cuCtxSetCurrent": [vp],
                    "cuModuleLoadData": [C.POINTER(vp), vp], "cuModuleGetFunction": [C.POINTER(vp), vp, C.c_char_p],
                    "cuMemAlloc_v2": [C.POINTER(u64), C.c_size_t], "cuMemFree_v2": [u64],
                    "cuMemcpyHtoD_v2": [u64, vp, C.c_size_t], "cuMemcpyDtoH_v2": [vp, u64, C.c_size_t],
                    "cuLaunchKernel": [vp, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, vp,
                                       C.POINTER(vp), C.POINTER(vp)],
                    "cuCtxSynchronize": [], "cuModuleUnload": [vp]}
        for n, a in self.sig.items():
            f = getattr(L, n); f.restype, f.argtypes = C.c_int, a
        self.ck(L.cuInit(0), "cuInit")
        self.dev = C.c_int(); self.ck(L.cuDeviceGet(C.byref(self.dev), 0), "cuDeviceGet")
        nm = C.create_string_buffer(256); L.cuDeviceGetName(nm, 256, self.dev); self.name = nm.value.decode()
        self.ctx = C.c_void_p(); self.ck(L.cuDevicePrimaryCtxRetain(C.byref(self.ctx), self.dev), "ctx")
        self.ck(L.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        self.mods = {}

    def ck(self, rc, what):
        if rc:
            raise RuntimeError(f"{what} failed: CUDA error {rc}")

    def run(self, case):
        name, ptx, kernel, _spv, args, grid, block = case
        L = self.L
        if ptx not in self.mods:
            text = nv_normalise(open(os.path.join(ROOT, ptx), "rb").read().replace(b"\0", b"").decode()).encode() + b"\0"
            m = C.c_void_p(); self.ck(L.cuModuleLoadData(C.byref(m), C.c_char_p(text)), f"cuModuleLoadData {ptx}")
            self.mods[ptx] = m
        f = C.c_void_p(); self.ck(L.cuModuleGetFunction(C.byref(f), self.mods[ptx], kernel.encode()), f"get {kernel}")
        holders, ptrs, outs = [], [], []
        for a in args:
            kind = a[0]
            if kind in ("in", "out", "inout"):
                n = a[2] if kind == "out" else len(a[2])
                nbytes = 4 * n
                d = C.c_uint64(); self.ck(L.cuMemAlloc_v2(C.byref(d), nbytes), "cuMemAlloc")
                data = bytes(nbytes) if kind == "out" else to_bytes(a[1], a[2])
                self.ck(L.cuMemcpyHtoD_v2(d.value, C.c_char_p(data), nbytes), "HtoD")
                holders.append(d); ptrs.append(C.cast(C.pointer(d), C.c_void_p))
                if kind != "in":
                    outs.append((d, nbytes))
            elif kind == "i32":
                v = C.c_int32(a[1]); holders.append(v); ptrs.append(C.cast(C.pointer(v), C.c_void_p))
            elif kind == "f32":
                v = C.c_float(a[1]); holders.append(v); ptrs.append(C.cast(C.pointer(v), C.c_void_p))
        params = (C.c_void_p * len(ptrs))(*ptrs)
        self.ck(L.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, None, params, None), f"launch {kernel}")
        self.ck(L.cuCtxSynchronize(), "sync")
        res = b""
        for d, nbytes in outs:
            buf = C.create_string_buffer(nbytes)
            self.ck(L.cuMemcpyDtoH_v2(buf, d.value, nbytes), "DtoH")
            res += buf.raw
        for h in holders:
            if isinstance(h, C.c_uint64):
                L.cuMemFree_v2(h.value)
        return res


# ----------------------------------------------------------------------------------------------- Intel (OpenCL)
class Intel:
    def __init__(self, device):
        sys.path.insert(0, HERE)
        import cl_suites
        self.D = cl_suites.Dev(device)
        self.name = self.D.cl.info_str(self.D.d, 0x102B).strip()

    def run(self, case):
        name, _ptx, kernel, spv, args, grid, block = case
        p, _ = self.D.program(spv)
        cargs = []
        for a in args:
            if a[0] in ("in", "out", "inout"):
                ct = C.c_float if a[1] == "f32" else C.c_uint32
                cargs.append((a[0], ct, a[2]))
            else:
                cargs.append(a)
        outs, _ms = self.D.launch(p, kernel, cargs, grid, block)
        res = b""
        for (a, o) in zip([x for x in args if x[0] in ("out", "inout")], outs):
            res += to_bytes(a[1], o)
        return res


def run(backend, device, out):
    be = Cuda() if backend == "cuda" else Intel(device)
    rec = {"backend": backend, "device": be.name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cases": {},
           "note": "cuda backend loads PTX via nv_normalise (dump headers dropped; sm_75 target; pre-Volta shfl -> shfl.sync full mask; add.s64 32-bit-immediate register -> immediate; .reg counts widened to cover uses)"
                   if backend == "cuda" else "opencl backend runs hw/suites SPIR-V translated from the ORIGINAL fixtures"}
    for case in cases():
        b = be.run(case)
        rec["cases"][case[0]] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "words": b.hex()}
        print(f"{case[0]:14s} {len(b):9d} B  sha256:16 {hashlib.sha256(b).hexdigest()[:16]}", flush=True)
    json.dump(rec, open(out, "w"))
    return 0


def compare(a_path, b_path):
    A, B = json.load(open(a_path)), json.load(open(b_path))
    ok = True
    print(f"A = {A['backend']} on {A['device']}\nB = {B['backend']} on {B['device']}")
    for name, ra in A["cases"].items():
        rb = B["cases"].get(name)
        if rb is None:
            print(f"  MISSING {name}"); ok = False; continue
        wa, wb = bytes.fromhex(ra["words"]), bytes.fromhex(rb["words"])
        diff = sum(1 for i in range(0, min(len(wa), len(wb)), 4) if wa[i:i + 4] != wb[i:i + 4])
        same = wa == wb
        ok &= same
        print(f"  {'BITWISE' if same else 'DIFFER '} {name:14s} {len(wa) // 4:8d} words  diff_words={diff}  "
              f"sha256:16 {ra['sha256'][:16]} / {rb['sha256'][:16]}")
    print("ALL BITWISE IDENTICAL" if ok else "NOT IDENTICAL")
    return 0 if ok else 1


def verify(run_path, ref_path):
    """Compare a run's per-case sha256 against a recorded reference (e.g. evidence/ab_rtx8000_20261210.json)."""
    R, F = json.load(open(run_path)), json.load(open(ref_path))
    ok = True
    print(f"run = {R['backend']} on {R['device'].strip()}\nref = {F['backend']} on {F['device'].strip()} ({ref_path})")
    for name, rf_ in F["cases"].items():
        rr = R["cases"].get(name)
        same = rr is not None and rr["sha256"] == rf_["sha256"] and rr["bytes"] == rf_["bytes"]
        ok &= same
        print(f"  {'BITWISE' if same else 'DIFFER '} {name:14s} {rf_['bytes'] // 4:8d} words  sha256:16 "
              f"{(rr or {}).get('sha256', '-')[:16]} / {rf_['sha256'][:16]}")
    print("ALL BITWISE IDENTICAL TO THE REFERENCE" if ok else "NOT IDENTICAL")
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--backend", choices=["cuda", "opencl"], required=True)
    r.add_argument("--device", choices=["gpu", "cpu"], default="gpu"); r.add_argument("--out", required=True)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    v = sub.add_parser("verify"); v.add_argument("run"); v.add_argument("--against", required=True)
    a = ap.parse_args()
    sys.exit(run(a.backend, a.device, a.out) if a.cmd == "run" else compare(a.a, a.b) if a.cmd == "compare"
             else verify(a.run, a.against))
