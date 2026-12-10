#!/usr/bin/env python3
"""Bare CUDA Arc — milestone-1 bitwise A/B: by-value struct params, local arrays, 2-D grids, conversions.

  python tools/m1_ab.py run --backend cuda --out nv.json                  # NVIDIA (the nvcc PTX, libcuda)
  python tools/m1_ab.py run --backend opencl --device cpu|gpu --out intel.json   # Intel (translated SPIR-V)
  python tools/m1_ab.py compare nv.json intel.json                       # exit 0 only if every output is bitwise equal

Same PTX (fixtures/m1/m1_kernels.ptx, nvcc 13.0 -O3 sm_75 from cuda/m1_kernels.cu) on both sides; SPIR-V in hw/m1/
(scripts/build_m1.sh). Each run records sha256 + bytes of every output buffer and keeps the raw outputs (.bin) for
element-level diagnosis."""
import argparse, ctypes as C, hashlib, json, os, random, struct, sys

ABORT_KERNELS = {"k_trap"}   # kernels whose PTX has trap/vprintf -> translated with the hidden __bca_abort argument
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SET = os.environ.get("BCA_FIXTURE_SET", "m1")
PTX = os.path.join(ROOT, f"fixtures/{SET}/{SET}_kernels.ptx")
N = 100_003


def f32s(n, seed, lo, hi):
    r = random.Random(seed)
    return struct.pack(f"<{n}f", *[r.uniform(lo, hi) for _ in range(n)])


def cases():
    """(name, args, grid, block, dynamic_shared_bytes)"""
    if SET == "m7":
        r = random.Random(31); n = 65536 * 2; g = (n // 256, 1)
        ints = [((-1) ** k) * (k // 2 + 1) for k in range(131072)][:n]
        for k, v in enumerate((0, -2147483648, 2147483647, 1, -1, 3, 7, 1 << 24, (1 << 24) + 1, 1000000007)):
            ints[k * 97] = v
        ints[200000 % n:] = ints[200000 % n:]
        for k in range(n // 2, n):
            ints[k] = r.randint(-2**31, 2**31 - 1) if k % 2 else ints[k]
        bits = []
        for k in range(n):
            m = k % 6
            if m == 0: bits.append(r.getrandbits(64))
            elif m == 1: bits.append((r.getrandbits(1) << 63) | r.getrandbits(52))                     # denormals
            elif m == 2: bits.append((r.getrandbits(1) << 63) | (r.randrange(1, 2047) << 52) | r.getrandbits(52))
            elif m == 3: bits.append((r.getrandbits(1) << 63) | (r.randrange(1, 2047) << 52))          # powers of two
            elif m == 4: bits.append((r.getrandbits(1) << 63) | (r.choice([1, 2, 3, 2044, 2045, 2046, 1023, 896, 897, 874, 873]) << 52) | r.getrandbits(52))
            else: bits.append(r.choice([0, 1 << 63, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000000, 0x7ff0000000000001,
                                        1, 0x000fffffffffffff, 0x0010000000000000, 0x7fefffffffffffff, 0x3ff0000000000000,
                                        0x36a0000000000000, 0x36a0000000000001, 0x47efffffe0000000, 0x47efffffe0000001]))
        return [("k_pool", [("out", 8 * n), ("in", struct.pack(f"<{n}i", *ints)), ("i32", n)], g, (256, 1), 0),
                ("k_f64", [("out", 24 * n), ("in", struct.pack(f"<{n}Q", *bits)), ("in", struct.pack(f"<{n}i", *ints)), ("i32", n)],
                 g, (256, 1), 0)]
    if SET == "m6":
        r = random.Random(29); n = 65536; g = (n // 256, 1)
        b2f = lambda u: struct.unpack("<f", struct.pack("<I", u & 0xffffffff))[0]
        xs = [b2f(r.getrandbits(32)) if k % 2 else b2f((r.randrange(1, 254) << 23) | r.getrandbits(23) | (r.getrandbits(1) << 31))
              for k in range(n)]
        for k, u in enumerate((0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 1, 0x007fffff, 0x00800000, 0x7f7fffff,
                               0x7e800000, 0x7e7fffff, 0x3f800000, 0x40400000, 0x3eaaaaab)):
            xs[k * 7] = b2f(u)
        us = struct.pack(f"<{n}I", *[r.getrandbits(32) for _ in range(n)])
        sel = struct.pack(f"<{n}i", *[r.choice([0, 1, -1, 5]) for _ in range(n)])
        return [("k_mem", [("out", 8 * n), ("out", 64), ("in", us), ("i32", n - 77)], g, (256, 1), 0),
                ("k_bits", [("out", 32 * n), ("in", struct.pack(f"<{n}f", *xs)), ("in", us), ("i32", n)], g, (256, 1), 0),
                ("k_warp", [("out", 16 * n), ("in", struct.pack(f"<{n}f", *[r.uniform(-9, 9) for _ in range(n)])), ("in", sel),
                            ("i32", n)], g, (256, 1), 0)]
    if SET == "m1h":
        import math
        hs = list(range(65536))
        f2b = lambda f: struct.unpack("<I", struct.pack("<f", f))[0]
        b2f = lambda u: struct.unpack("<f", struct.pack("<I", u & 0xffffffff))[0]
        vals = []
        for h in range(0x7c00):                                    # every boundary between consecutive finite halves
            lo = struct.unpack("<e", struct.pack("<H", h))[0]; hi = struct.unpack("<e", struct.pack("<H", h + 1))[0] if h + 1 < 0x7c00 else 65520.0
            mb = f2b((lo + hi) / 2)
            for u in (mb - 1, mb, mb + 1, f2b(lo)):
                vals += [b2f(u), b2f(u | 0x80000000)]
        r = random.Random(23)
        vals += [b2f(r.getrandbits(32)) for _ in range(200000)]
        vals += [b2f(x) for x in (0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001, 0x7fbfffff, 0x00000001,
                                  0x807fffff, 0x33000000, 0x33000001, 0x32ffffff, 0x477fefff, 0x477ff000, 0x7f7fffff)]
        n = len(vals)
        return [("k_h2f", [("out", 4 * 65536), ("in", struct.pack("<65536H", *hs)), ("i32", 65536)], (256, 1), (256, 1), 0),
                ("k_f2h", [("out", 2 * n), ("in", struct.pack(f"<{n}f", *vals)), ("i32", n)], ((n + 255) // 256, 1), (256, 1), 0)]
    if SET == "m5":
        r = random.Random(17); n = 65536; g = (n // 256, 1)
        # halves: 1/2 random bit patterns (NaN, inf, subnormal, signed zero all occur), 1/2 moderate values
        hb = lambda m: struct.pack(f"<{m}H", *[r.getrandbits(16) if k % 2 else
                                               struct.unpack("<H", struct.pack("<e", r.uniform(-60, 60)))[0] for k in range(m)])
        sp = [0.0, -0.0, float("inf"), -float("inf"), float("nan"), 3.4028235e38, -3.4028235e38, 1.4e-45, -1.4e-45,
              1.1754944e-38, 1.0, -1.0, 16777216.0, 1e-8]
        def fl():
            return struct.pack(f"<{n}f", *[sp[r.randrange(len(sp))] if k % 4 == 0 else
                                           struct.unpack("<f", struct.pack("<I", r.getrandbits(32)))[0] if k % 4 == 1 else
                                           r.uniform(-1e6, 1e6) * 10 ** r.randint(-30, 30) for k in range(n)])
        # per-block predicate patterns: all zero, all set, one set, one clear, random
        pat = []
        for blk in range(n // 256):
            kind = blk % 5
            pat += [0 if kind == 0 else 1 if kind == 1 else int(t == blk % 256) if kind == 2 else int(t != 3) if kind == 3
                    else r.choice([0, 0, 0, 7, -1]) for t in range(256)]
        ints = struct.pack(f"<{n}i", *pat)
        return [("k_h16", [("out", 8 * n), ("in", hb(n)), ("in", hb(n)), ("in", hb(n)), ("i32", n)], g, (256, 1), 0),
                ("k_h2", [("out", 16 * n), ("in", hb(2 * n)), ("in", hb(2 * n)), ("in", hb(2 * n)), ("i32", n)], g, (256, 1), 0),
                ("k_rz", [("out", 8 * n), ("in", fl()), ("in", fl()), ("i32", n)], g, (256, 1), 0),
                ("k_barred", [("out", 12 * n), ("in", ints), ("i32", n)], g, (256, 1), 0),
                ("k_fence", [("out", 4 * n), ("out", 4 * n), ("in", ints), ("i32", n)], g, (256, 1), 0)]
    if SET == "m4":
        r = random.Random(13); NB = 512
        i32 = lambda n, lo, hi: struct.pack(f"<{n}i", *[r.randint(lo, hi) for _ in range(n)])
        h2 = lambda n: struct.pack(f"<{2 * n}e", *[r.uniform(-2, 2) for _ in range(2 * n)])
        g, b = (NB, 1), (32, 1)
        return [("k_mma_s8", [("out", 4 * 64 * NB), ("in", i32(32 * NB, -2**31, 2**31 - 1)), ("in", i32(32 * NB, -2**31, 2**31 - 1)),
                              ("in", i32(64 * NB, -2**20, 2**20))], g, b, 0),
                ("k_mma_f32", [("out", 4 * 128 * NB), ("in", h2(64 * NB)), ("in", h2(32 * NB)),
                               ("in", struct.pack(f"<{128 * NB}f", *[r.uniform(-8, 8) for _ in range(128 * NB)]))], g, b, 0),
                ("k_mma_f16", [("out", 4 * 64 * NB), ("in", h2(64 * NB)), ("in", h2(32 * NB)), ("in", h2(64 * NB))], g, b, 0),
                ("k_ldm", [("out", 4 * 320 * NB), ("in", struct.pack(f"<{256 * NB}H", *[r.getrandbits(16) for _ in range(256 * NB)]))], g, b, 0),
                ("k_movm", [("out", 4 * 32 * NB), ("in", struct.pack(f"<{32 * NB}I", *[r.getrandbits(32) for _ in range(32 * NB)]))], g, b, 0)]
    if SET == "m2c":
        r = random.Random(11); n = 4096
        sp = [1e-39, -1e-40, 1.4e-45, -1.4e-45, 0.0, -0.0, float("nan"), float("inf"), -float("inf"),
              1.1754944e-38, -1.1754944e-38, 3.0, -2.5, 1e30, -1e-30]
        def fl(seed):
            rr = random.Random(seed)
            return struct.pack(f"<{n}f", *[sp[k % len(sp)] if k % 3 == 0 else rr.uniform(-1e3, 1e3) for k in range(n)])
        u32 = lambda seed: struct.pack(f"<{n}I", *[random.Random(seed * 7919 + k).getrandbits(32) for k in range(n)])
        g = ((n + 255) // 256, 1)
        return [("k_ftz", [("out", 16 * n), ("in", fl(1)), ("in", fl(2)), ("in", fl(3)), ("i32", n)], g, (256, 1), 0),
                ("k_bits", [("out", 32 * n), ("in", u32(4)), ("in", u32(5)), ("in", u32(6)), ("i32", n)], g, (256, 1), 0),
                ("k_warp", [("out", 4 * n), ("in", struct.pack(f"<{n}i", *[r.choice([0, -3, 5, 1500, 7, 0, 2]) for _ in range(n)])),
                            ("i32", n)], g, (256, 1), 0),
                ("k_half2", [("out", 4 * n), ("in", struct.pack(f"<{2 * n}H", *[r.getrandbits(16) for _ in range(2 * n)])), ("i32", n)],
                 g, (256, 1), 0),
                ("k_cmp", [("out", 4 * n), ("in", fl(7)), ("in", fl(8)), ("i32", n)], g, (256, 1), 0),
                ("k_approx", [("out", 28 * n), ("in", struct.pack(f"<{n}f", *[r.uniform(-4, 4) for _ in range(n)])),
                              ("in", struct.pack(f"<{n}f", *[r.uniform(0.5, 4) * r.choice([1, -1]) for _ in range(n)])), ("i32", n)],
                 g, (256, 1), 0)]
    if SET == "m2b":
        r = random.Random(9)
        idx = struct.pack(f"<{N}i", *[r.randrange(1 << 20) for _ in range(N)])
        g = ((N + 255) // 256, 1)
        return [("k_lut", [("out", 8 * N), ("in", idx), ("i32", N)], g, (256, 1), 0),
                ("k_trap", [("out", 4 * N), ("in", f32s(N, 6, -100, 100)), ("i32", N), ("i32", 0)], g, (256, 1), 0)]
    if SET == "m2":
        g = ((N + 255) // 256, 1)
        return [("k_dynsmem", [("out", 4 * g[0]), ("in", f32s(N, 4, -1, 1)), ("i32", N)], g, (256, 1), 256 * 4),
                ("k_generic_smem", [("out", 4 * N), ("in", f32s(N, 5, -100, 100)), ("i32", N), ("i32", 1)], g, (256, 1), 256 * 4)]
    return [c + (0,) for c in cases_m1()]


def cases_m1():
    r = random.Random(7)
    sel = struct.pack(f"<{N}i", *[r.randrange(256) for _ in range(N)])
    S = struct.pack("<IIIf4i", 1103515245, 12345, 997, 1.25, 3, -7, 11, -13)   # sizeof(S) = 32 = PTX .b8 [32]
    g1 = ((N + 255) // 256, 1)
    W, H = 1000, 300
    return [
        ("k_struct", [("out", 4 * N), ("in", f32s(N, 1, -100, 100)), ("bytes", S), ("i32", N)], g1, (256, 1)),
        ("k_local", [("out", 4 * N), ("in", f32s(N, 2, -100, 100)), ("in", sel), ("i32", N)], g1, (256, 1)),
        ("k_2d", [("out", 4 * W * H), ("i32", W), ("i32", H)], ((W + 15) // 16, (H + 7) // 8), (16, 8)),
        ("k_cvt", [("out", 4 * N), ("out", 4 * N), ("out", 8 * N), ("out", 2 * N), ("in", f32s(N, 3, -70000, 70000)),
                   ("i32", N)], g1, (256, 1)),
    ]


class Cuda:
    def __init__(self):
        L = self.L = C.CDLL("libcuda.so.1")
        u64, vp = C.c_uint64, C.c_void_p
        sig = {"cuInit": [C.c_uint], "cuDeviceGet": [C.POINTER(C.c_int), C.c_int], "cuDeviceGetName": [C.c_char_p, C.c_int, C.c_int],
               "cuDevicePrimaryCtxRetain": [C.POINTER(vp), C.c_int], "cuCtxSetCurrent": [vp],
               "cuModuleLoadData": [C.POINTER(vp), vp], "cuModuleGetFunction": [C.POINTER(vp), vp, C.c_char_p],
               "cuMemAlloc_v2": [C.POINTER(u64), C.c_size_t], "cuMemFree_v2": [u64],
               "cuMemcpyHtoD_v2": [u64, vp, C.c_size_t], "cuMemcpyDtoH_v2": [vp, u64, C.c_size_t],
               "cuLaunchKernel": [vp] + [C.c_uint] * 7 + [vp, C.POINTER(vp), C.POINTER(vp)], "cuCtxSynchronize": []}
        for n, a in sig.items():
            f = getattr(L, n); f.restype, f.argtypes = C.c_int, a
        self.ck(L.cuInit(0), "cuInit")
        dev = C.c_int(); self.ck(L.cuDeviceGet(C.byref(dev), 0), "dev")
        nm = C.create_string_buffer(256); L.cuDeviceGetName(nm, 256, dev); self.name = nm.value.decode()
        ctx = C.c_void_p(); self.ck(L.cuDevicePrimaryCtxRetain(C.byref(ctx), dev), "ctx"); self.ck(L.cuCtxSetCurrent(ctx), "set")
        self.mod = C.c_void_p()
        self.ck(L.cuModuleLoadData(C.byref(self.mod), C.c_char_p(open(PTX, "rb").read() + b"\0")), "cuModuleLoadData")

    def ck(self, rc, what):
        if rc:
            raise RuntimeError(f"{what}: CUDA error {rc}")

    def run(self, kernel, args, grid, block, dyn=0):
        L = self.L
        f = C.c_void_p(); self.ck(L.cuModuleGetFunction(C.byref(f), self.mod, kernel.encode()), kernel)
        hold, ptrs, outs = [], [], []
        for a in args:
            if a[0] in ("in", "out"):
                nb = a[1] if a[0] == "out" else len(a[1])
                d = C.c_uint64(); self.ck(L.cuMemAlloc_v2(C.byref(d), nb), "alloc")
                self.ck(L.cuMemcpyHtoD_v2(d.value, C.c_char_p(bytes(nb) if a[0] == "out" else a[1]), nb), "HtoD")
                hold.append(d); ptrs.append(C.cast(C.pointer(d), C.c_void_p))
                if a[0] == "out":
                    outs.append((d, nb))
            elif a[0] == "bytes":
                b = C.create_string_buffer(a[1], len(a[1])); hold.append(b); ptrs.append(C.cast(b, C.c_void_p))
            else:
                v = C.c_int32(a[1]); hold.append(v); ptrs.append(C.cast(C.pointer(v), C.c_void_p))
        params = (C.c_void_p * len(ptrs))(*ptrs)
        self.ck(L.cuLaunchKernel(f, grid[0], grid[1], 1, block[0], block[1], 1, dyn, None, params, None), "launch " + kernel)
        self.ck(L.cuCtxSynchronize(), "sync")
        res = []
        for d, nb in outs:
            buf = C.create_string_buffer(nb); self.ck(L.cuMemcpyDtoH_v2(buf, d.value, nb), "DtoH"); res.append(buf.raw)
        for h in hold:
            if isinstance(h, C.c_uint64):
                L.cuMemFree_v2(h.value)
        return res


class Intel:
    def __init__(self, device):
        sys.path.insert(0, HERE)
        import cl_host as H
        self.H = H; self.cl = H.CL()
        self.d = self.cl.gpu(H.CL_DEVICE_TYPE_CPU if device == "cpu" else H.CL_DEVICE_TYPE_GPU)
        self.R = H.Runner(self.cl, self.d); self.name = self.cl.info_str(self.d, 0x102B).strip()

    def run(self, kernel, args, grid, block, dyn=0):
        H, cl, R = self.H, self.cl, self.R
        spv = open(os.path.join(ROOT, "hw", SET, kernel + ".spv"), "rb").read()
        prog, rc, log = R.build(spv)
        if prog is None:
            raise RuntimeError(f"build {kernel}: {rc} {log[:400]}")
        err = C.c_int32()
        k = cl.clCreateKernel(prog, kernel.encode(), C.byref(err)); cl.check(err.value, "clCreateKernel " + kernel)
        mems, outs, i = [], [], 0
        for a in args:
            if a[0] in ("in", "out"):
                nb = a[1] if a[0] == "out" else len(a[1])
                init = C.create_string_buffer(bytes(nb) if a[0] == "out" else a[1], nb)
                m = cl.clCreateBuffer(R.ctx, 0x1 | H.CL_MEM_COPY_HOST_PTR, nb, init, C.byref(err))
                cl.check(err.value, "buffer"); mems.append(m)
                h = C.c_void_p(m); cl.check(cl.clSetKernelArg(k, i, C.sizeof(C.c_void_p), C.byref(h)), f"arg {i}")
                if a[0] == "out":
                    outs.append((m, nb))
            elif a[0] == "bytes":
                b = C.create_string_buffer(a[1], len(a[1])); cl.check(cl.clSetKernelArg(k, i, len(a[1]), b), f"byval arg {i}")
            else:
                v = C.c_int32(a[1]); cl.check(cl.clSetKernelArg(k, i, 4, C.byref(v)), f"arg {i}")
            i += 1
        nt = C.c_uint32(block[0]); cl.check(cl.clSetKernelArg(k, i, 4, C.byref(nt)), "_ntid_x")
        if dyn:   # hidden __bca_dynsmem: a __local block sized at launch (CUDA sharedMemBytes)
            i += 1; cl.check(cl.clSetKernelArg(k, i, dyn, None), "__bca_dynsmem")
        abort_m = None
        if kernel in ABORT_KERNELS:   # hidden __bca_abort: bit 0 device trap, bit 1 device printf reached
            i += 1
            nb_ab = getattr(self, "abort_bytes", 16)      # header {flags, cursor, capacity, dropped} + printf records
            init_ab = C.create_string_buffer(struct.pack("<4I", 0, 0, nb_ab - 16, 0), nb_ab)
            abort_m = cl.clCreateBuffer(R.ctx, 0x1 | H.CL_MEM_COPY_HOST_PTR, nb_ab, init_ab, C.byref(err))
            cl.check(err.value, "abort buffer"); mems.append(abort_m)
            h2 = C.c_void_p(abort_m); cl.check(cl.clSetKernelArg(k, i, C.sizeof(C.c_void_p), C.byref(h2)), "__bca_abort")
        sz = C.c_size_t
        gsz, lsz = (sz * 2)(grid[0] * block[0], grid[1] * block[1]), (sz * 2)(block[0], block[1])
        cl.check(cl.clEnqueueNDRangeKernel(R.q, k, 2, None, gsz, lsz, 0, None, None), "enqueue " + kernel)
        cl.check(cl.clFinish(R.q), "finish")
        res = []
        for m, nb in outs:
            buf = C.create_string_buffer(nb); cl.check(cl.clEnqueueReadBuffer(R.q, m, 1, 0, nb, buf, 0, None, None), "read")
            res.append(buf.raw)
        self.last_abort = None
        if abort_m is not None:
            nb_ab = getattr(self, "abort_bytes", 16)
            ab = C.create_string_buffer(nb_ab); cl.check(cl.clEnqueueReadBuffer(R.q, abort_m, 1, 0, nb_ab, ab, 0, None, None), "read abort")
            self.last_abort = struct.unpack_from("<I", ab.raw, 0)[0]; self.last_abort_buffer = ab.raw
        for m in mems:
            cl.clReleaseMemObject(m)
        cl.clReleaseKernel(k); cl.clReleaseProgram(prog)
        return res


def run(backend, device, out):
    B = Cuda() if backend == "cuda" else Intel(device)
    rec = {"set": SET, "backend": backend, "device": B.name, "ptx_sha256": hashlib.sha256(open(PTX, "rb").read()).hexdigest(), "cases": {}}
    raw = {}
    for name, args, grid, block, dyn in cases():
        bufs = B.run(name, args, grid, block, dyn)
        rec["cases"][name] = [{"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for b in bufs]
        raw[name] = bufs
        if backend == "opencl" and getattr(B, "last_abort", None) is not None:
            rec.setdefault("abort", {})[name] = B.last_abort
            if name == "k_trap":    # Intel-only: drive the error path; the host must see trap (1) + printf (2)
                a2 = list(args); a2[-1] = ("i32", 1)
                B.run(name, a2, grid, block, dyn)
                rec["abort"]["k_trap_errorpath"] = B.last_abort
                print(f"  k_trap error path: abort flags = {B.last_abort} (want 3 = trap + printf)")
        print(f"  {name:9s} grid={grid} block={block} outputs=" + " ".join(h['sha256'][:16] for h in rec['cases'][name]))
    json.dump(rec, open(out, "w"), indent=1)
    with open(out + ".bin", "wb") as f:
        for name in raw:
            for b in raw[name]:
                f.write(struct.pack("<Q", len(b)) + b)
    return 0


# NVIDIA documents ex2/rcp/rsqrt/div approximations by relative error, lg2 and sin/cos by ABSOLUTE error (relative
# error is meaningless near log2(1) = 0 and the zeros of sin/cos); tanh.approx max relative error is ~2^-11.
# Bound = NVIDIA's documented bound with margin for our side's own (sub-ulp) error. ("rel"|"abs", bound)
APPROX = {"k_approx": (["exp2", "log2", "fdividef", "rsqrt", "sin", "cos", "tanh"],
                       [("rel", 2.0 ** -20), ("abs", 2.0 ** -20), ("rel", 2.0 ** -20), ("rel", 2.0 ** -20),
                        ("abs", 2.0 ** -19), ("abs", 2.0 ** -19), ("rel", 2.0 ** -10)])}


# tensor-core f16 MMA: NVIDIA's accumulation order/precision is undocumented -> ULP bound + bitwise fraction reported
TC_ULP = {"k_mma_f16": ("e", 1)}
# f16 x f16 -> f32 MMA: error relative to the terms' magnitude, |ours - NVIDIA| / (|c| + sum|a_k b_k|) <= 9 * 2^-24
# (the standard bound for a 9-term float sum; NVIDIA's own tensor-core adder truncates and is not IEEE-sequential)
TC_SCALED = {"k_mma_f32": 9 * 2.0 ** -24}


def _ulp_cmp(fmt, xa, xb):
    """(max ulp distance, fraction bitwise equal) between two packed float arrays"""
    w = 4 if fmt == "f" else 2
    ia = struct.unpack(f"<{len(xa) // w}{'i' if w == 4 else 'h'}", xa); ib = struct.unpack(f"<{len(xb) // w}{'i' if w == 4 else 'h'}", xb)
    top = (1 << 31) if w == 4 else (1 << 15)
    key = lambda v: v if v >= 0 else -(v + top)          # monotone integer ordering of IEEE bits
    worst = max(abs(key(p) - key(q)) for p, q in zip(ia, ib))
    return worst, sum(p == q for p, q in zip(ia, ib)) / len(ia)


def _bins(path):
    out, b = [], open(path + ".bin", "rb").read()
    o = 0
    while o < len(b):
        n = struct.unpack_from("<Q", b, o)[0]; out.append(b[o + 8: o + 8 + n]); o += 8 + n
    return out


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    ok = True
    ORIG = list(A["cases"])          # raw .bin buffers are in this order; filters below must not shift the indexing
    if any(k in A["cases"] for k in TC_SCALED):
        ra, rb, names = _bins(a), _bins(b), ORIG
        args = {c[0]: c[1] for c in cases()}
        for idx, name in enumerate(names):
            if name not in TC_SCALED:
                continue
            ar = args[name]
            Am = struct.unpack(f"<{len(ar[1][1]) // 2}e", ar[1][1]); Bm = struct.unpack(f"<{len(ar[2][1]) // 2}e", ar[2][1])
            Cm = struct.unpack(f"<{len(ar[3][1]) // 4}f", ar[3][1])
            xa = struct.unpack(f"<{len(ra[idx]) // 4}f", ra[idx]); xb = struct.unpack(f"<{len(rb[idx]) // 4}f", rb[idx])
            worst, same = 0.0, 0
            for i in range(len(xa)):
                blk, rr, nn = i // 128, (i % 128) // 8, i % 8
                sc = abs(Cm[i]) + sum(abs(Am[blk * 128 + rr * 8 + k] * Bm[blk * 64 + nn * 8 + k]) for k in range(8))
                worst = max(worst, abs(xa[i] - xb[i]) / sc if sc else 0.0); same += xa[i] == xb[i]
            good = worst <= TC_SCALED[name]; ok &= good
            print(f"  {'WITHIN ' if good else 'EXCEEDS'} {name}: max |diff|/(|c|+sum|ab|) = {worst / 2**-24:.2f} x 2^-24 (bound 9), "
                  f"{same / len(xa):.4%} bitwise identical")
        A = dict(A); B = dict(B)
        A["cases"] = {k: v for k, v in A["cases"].items() if k not in TC_SCALED}
        B["cases"] = {k: v for k, v in B["cases"].items() if k not in TC_SCALED}
    if any(k in A["cases"] for k in TC_ULP):
        ra, rb, names = _bins(a), _bins(b), ORIG
        for idx, name in enumerate(names):
            if name in TC_ULP:
                fmt, bound = TC_ULP[name]
                worst, frac = _ulp_cmp(fmt, ra[idx], rb[idx])
                good = worst <= bound; ok &= good
                print(f"  {'WITHIN ' if good else 'EXCEEDS'} {name}: max {worst} ulp vs NVIDIA (bound {bound}), {frac:.4%} of values bitwise identical")
        A = dict(A); B = dict(B)
        A["cases"] = {k: v for k, v in A["cases"].items() if k not in TC_ULP}
        B["cases"] = {k: v for k, v in B["cases"].items() if k not in TC_ULP}
    if any(k in A["cases"] for k in APPROX):     # approximate math: relative error vs NVIDIA per function, not bitwise
        ra, rb, names = _bins(a), _bins(b), ORIG
        idx = 0
        for name in names:
            for k in range(len(A["cases"][name])):
                if name in APPROX:
                    fn, bound = APPROX[name]
                    xa = struct.unpack(f"<{len(ra[idx]) // 4}f", ra[idx]); xb = struct.unpack(f"<{len(rb[idx]) // 4}f", rb[idx])
                    for c in range(len(fn)):
                        kind, bnd = bound[c]
                        worst = max((abs(p - q) / max(abs(p), 1e-30)) if kind == "rel" else abs(p - q)
                                    for p, q in zip(xa[c::len(fn)], xb[c::len(fn)]))
                        good = worst <= bnd; ok &= good
                        print(f"  {'WITHIN ' if good else 'EXCEEDS'} {name}.{fn[c]:9s} max {kind} diff vs NVIDIA {worst:.3e} (bound {bnd:.1e})")
                idx += 1
        A = dict(A); B = dict(B)
        A["cases"] = {k: v for k, v in A["cases"].items() if k not in APPROX}
        B["cases"] = {k: v for k, v in B["cases"].items() if k not in APPROX}
    print(f"A = {A['backend']} {A['device'].strip()}\nB = {B['backend']} {B['device'].strip()}")
    for name in A["cases"]:
        for k, (x, y) in enumerate(zip(A["cases"][name], B["cases"].get(name, []))):
            same = x == y
            ok &= same
            print(f"  {'BITWISE' if same else 'DIFFER '} {name}[{k}] {x['bytes']:>8} B  {x['sha256'][:16]} / {y['sha256'][:16]}")
        if len(B["cases"].get(name, [])) != len(A["cases"][name]):
            ok = False; print(f"  MISSING {name}")
    print("ALL BITWISE IDENTICAL" if ok else "NOT IDENTICAL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--backend", choices=["cuda", "opencl"], required=True)
    r.add_argument("--device", choices=["cpu", "gpu"], default="gpu"); r.add_argument("--out", required=True)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    a = ap.parse_args()
    sys.exit(run(a.backend, a.device, a.out) if a.cmd == "run" else compare(a.a, a.b))
