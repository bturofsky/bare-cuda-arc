#!/usr/bin/env python3
"""Bare CUDA Arc — on-device suites (the Intel counterpart of Bare CUDA Metal's v2/v3 suites).

  python tools/cl_suites.py [--device gpu|cpu] [--suites a,b,...] [--out DIR]

Every suite launches translated CUDA kernels (hw/suites/*.spv, built by scripts/build_suites.sh) through the vendor
OpenCL API and checks EVERY output element against CPU truth. Exit 0 only if all selected suites pass.

  launch    two launches on one cached program, buffer rebind (2 x 1024/1024)
  realfat   real CUDA 12.4 nvcc fatbin (LZ4 PTX) -> arcscan -> translator -> launch (1024/1024)
  compress  zstd and deflate fatbin entries (2 x 1024/1024)
  multi     two kernels from ONE module, float-scalar binding, cached relaunch (3 launches)
  loop      grid-stride loop with %nctaid.x: 512 threads x 2 iterations over 1024 elements
  reduce    __shared__ tree reduction with barriers -> 32896 EXACTLY; atom.global.add across 128 threads -> 128
  pool      two __shared__ arrays in one pooled allocation: out = {in[0], 2*in[31]}
  shfl      ISA-exact shuffles: butterfly warp-sum, inclusive scan (up + d|p predicate, @p adds), selp.u64 address
  simd      shfl.idx lane-0 broadcast; selp.f32 with a 0f00000000 immediate
  stream    non-blocking enqueue + event wait; GPU timestamps -> elapsed > 0
  gemm      nvcc-compiled tiled shared-memory SGEMM, translated: 128^3, every element vs float64 truth
  perf      GPU-clock gate: translated vectorAdd vs hand-written native baseline, median of 30, ratio <= 2.0
  isa_cache device binary saved from the first build (CL_PROGRAM_BINARIES) and reloaded with
            clCreateProgramWithBinary: identical results, load time recorded
Device for the suites: the Intel OpenCL device (GPU by default; --device cpu = Intel's CPU runtime, a functional
pre-check that is NOT the hardware gate).
"""
import ctypes as C, hashlib, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cl_host as H

HW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hw", "suites")
F32 = lambda x: C.c_float(x).value
CL_PROGRAM_BINARY_SIZES, CL_PROGRAM_BINARIES = 0x1165, 0x1166


class Dev:
    def __init__(self, device):
        self.cl = H.CL()
        cl = self.cl
        self.d = cl.gpu(H.CL_DEVICE_TYPE_CPU if device == "cpu" else H.CL_DEVICE_TYPE_GPU)
        self.R = H.Runner(cl, self.d)
        self.progs = {}
        for name, res, args in (
            ("clGetProgramInfo", H.i32, [H.vp, H.u32, H.sz, H.vp, C.POINTER(H.sz)]),
            ("clCreateProgramWithBinary", H.vp, [H.vp, H.u32, C.POINTER(H.vp), C.POINTER(H.sz), C.POINTER(C.c_char_p),
                                                 C.POINTER(H.i32), C.POINTER(H.i32)]),
            ("clWaitForEvents", H.i32, [H.u32, C.POINTER(H.vp)]),
            ("clFlush", H.i32, [H.vp]),
        ):
            f = getattr(cl.L, name); f.restype, f.argtypes = res, args
            setattr(self, name, f)

    def program(self, spv_name):
        if spv_name not in self.progs:
            b = open(os.path.join(HW, spv_name), "rb").read()
            p, rc, log = self.R.build(b)
            if p is None:
                raise RuntimeError(f"build {spv_name} failed rc={rc}: {log[:400]}")
            self.progs[spv_name] = (p, hashlib.sha256(b).hexdigest())
        return self.progs[spv_name]

    def launch(self, prog, kernel, args, groups, block, wait=True):
        """args: ('in', ctype, list) | ('out', ctype, n) | ('inout', ctype, list) | ('i32', v) | ('f32', v).
        _ntid_x (= block) is appended (the family's blockDim-as-data convention). Returns (outputs, gpu_ms, event)."""
        cl, R, err = self.cl, self.R, H.i32()
        k = cl.clCreateKernel(prog, kernel.encode(), C.byref(err)); cl.check(err.value, f"clCreateKernel {kernel}")
        mems, outs, hold = [], [], []
        for i, a in enumerate(args):
            kind = a[0]
            if kind in ("in", "out", "inout"):
                ct, data = a[1], a[2]
                n = data if kind == "out" else len(data)
                arr = (ct * n)() if kind == "out" else (ct * n)(*data)
                flags = H.CL_MEM_COPY_HOST_PTR if kind != "out" else 0
                flags |= H.CL_MEM_READ_ONLY if kind == "in" else 0
                m = cl.clCreateBuffer(R.ctx, flags or 1, C.sizeof(arr), arr if kind != "out" else None, C.byref(err))
                cl.check(err.value, "clCreateBuffer"); mems.append(m); hold.append(arr)
                h = H.vp(m); cl.check(cl.clSetKernelArg(k, i, C.sizeof(H.vp), C.byref(h)), f"arg {i}")
                if kind != "in":
                    outs.append((m, arr))
            elif kind == "i32":
                v = H.i32(a[1]); cl.check(cl.clSetKernelArg(k, i, 4, C.byref(v)), f"arg {i}")
            elif kind == "f32":
                v = C.c_float(a[1]); cl.check(cl.clSetKernelArg(k, i, 4, C.byref(v)), f"arg {i}")
        nt = H.u32(block); cl.check(cl.clSetKernelArg(k, len(args), 4, C.byref(nt)), "arg _ntid_x")
        gsz, lsz, ev = (H.sz * 1)(groups * block), (H.sz * 1)(block), H.vp()
        cl.check(cl.clEnqueueNDRangeKernel(R.q, k, 1, None, gsz, lsz, 0, None, C.byref(ev)), f"enqueue {kernel}")
        if not wait:
            return mems, outs, ev, k
        return self.finish(mems, outs, ev, k)

    def finish(self, mems, outs, ev, k):
        cl, R = self.cl, self.R
        evs = (H.vp * 1)(ev); cl.check(self.clWaitForEvents(1, evs), "clWaitForEvents")
        results = []
        for m, arr in outs:
            cl.check(cl.clEnqueueReadBuffer(R.q, m, 1, 0, C.sizeof(arr), arr, 0, None, None), "read")
            results.append(list(arr))
        s, e = H.u64(), H.u64()
        cl.clGetEventProfilingInfo(ev, H.CL_PROFILING_COMMAND_START, 8, C.byref(s), None)
        cl.clGetEventProfilingInfo(ev, H.CL_PROFILING_COMMAND_END, 8, C.byref(e), None)
        cl.clReleaseEvent(ev)
        for m in mems:
            cl.clReleaseMemObject(m)
        cl.clReleaseKernel(k)
        return results, (e.value - s.value) / 1e6


def bad(got, want):
    return sum(1 for g, w in zip(got, want) if g != w) + abs(len(got) - len(want))


def rnd_floats(n, seed, lo=-100, hi=100):
    r = random.Random(seed)
    return [F32(r.uniform(lo, hi)) for _ in range(n)]


def ints_as_floats(n, seed, lo=-8, hi=8):
    r = random.Random(seed)
    return [float(r.randint(lo, hi)) for _ in range(n)]


# ---------------------------------------------------------------------------------------------------------- suites
def s_launch(D):
    p, _ = D.program("vectorAdd.spv"); n = 1024; out = []
    for seed in (1, 2):
        a, b = rnd_floats(n, seed), rnd_floats(n, seed + 10)
        (c,), ms = D.launch(p, "_Z9vectorAddPKfS0_Pfi", [("in", C.c_float, a), ("in", C.c_float, b), ("out", C.c_float, n), ("i32", n)], 4, 256)
        out.append(bad(c, [F32(x + y) for x, y in zip(a, b)]))
    return {"ok": out == [0, 0], "mismatches": out, "checked": "2x1024"}


def _fatbin(D, name):
    p, sha = D.program(f"fatbin_{name}.spv"); n = 1024
    a, b = rnd_floats(n, 3), rnd_floats(n, 4)
    (c,), _ = D.launch(p, "_Z9vectorAddPKfS0_Pfi", [("in", C.c_float, a), ("in", C.c_float, b), ("out", C.c_float, n), ("i32", n)], 4, 256)
    return bad(c, [F32(x + y) for x, y in zip(a, b)])


def s_realfat(D):
    m = _fatbin(D, "real")
    return {"ok": m == 0, "mismatches": m, "checked": "1024 (real nvcc 12.4 fatbin, LZ4 PTX)"}


def s_compress(D):
    m = [_fatbin(D, "zstd"), _fatbin(D, "deflate")]
    return {"ok": m == [0, 0], "mismatches": m, "checked": "zstd 1024 + deflate 1024"}


def s_multi(D):
    p, _ = D.program("multi.spv"); n = 1024
    a, b = rnd_floats(n, 5), rnd_floats(n, 6)
    (c,), _ = D.launch(p, "_Z9vectorAddPKfS0_Pfi", [("in", C.c_float, a), ("in", C.c_float, b), ("out", C.c_float, n), ("i32", n)], 4, 256)
    m1 = bad(c, [F32(x + y) for x, y in zip(a, b)])
    (s,), _ = D.launch(p, "_Z5scalePffi", [("inout", C.c_float, c), ("f32", 2.5), ("i32", n)], 4, 256)
    m2 = bad(s, [F32(F32(x + y) * F32(2.5)) for x, y in zip(a, b)])
    (c2,), _ = D.launch(p, "_Z9vectorAddPKfS0_Pfi", [("in", C.c_float, b), ("in", C.c_float, a), ("out", C.c_float, n), ("i32", n)], 4, 256)
    m3 = bad(c2, [F32(y + x) for x, y in zip(a, b)])
    return {"ok": [m1, m2, m3] == [0, 0, 0], "mismatches": [m1, m2, m3], "checked": "vectorAdd, scale(f32 2.5), cached vectorAdd"}


def s_loop(D):
    p, _ = D.program("scaleLoop.spv"); n = 1024
    a = rnd_floats(n, 7)
    (o,), _ = D.launch(p, "_Z9scaleLoopPffi", [("inout", C.c_float, a), ("f32", 3.0), ("i32", n)], 2, 256)
    m = bad(o, [F32(x * F32(3.0)) for x in a])
    return {"ok": m == 0, "mismatches": m, "checked": "1024 by 512 threads x 2 iterations (grid-stride, %nctaid.x)"}


def s_reduce(D):
    p, _ = D.program("blockSum.spv")
    a = [float(i + 1) for i in range(256)]
    (o,), _ = D.launch(p, "_Z8blockSumPPfS_i", [("out", C.c_float, 1), ("in", C.c_float, a), ("i32", 256)], 1, 256)
    q, _ = D.program("atomicCount.spv")
    (cnt,), _ = D.launch(q, "_Z11atomicCountPi", [("inout", C.c_uint32, [0])], 4, 32)
    ok = o[0] == 32896.0 and cnt[0] == 128
    return {"ok": ok, "blockSum": o[0], "want": 32896.0, "atomicCount": cnt[0], "want_count": 128}


def s_pool(D):
    p, _ = D.program("dualSum.spv")
    a = ints_as_floats(64, 8)
    (o,), _ = D.launch(p, "_Z7dualSumPf00", [("inout", C.c_float, [0.0, 0.0]), ("in", C.c_float, a)], 1, 64)
    want = [a[0], F32(a[31] * 2.0)]
    return {"ok": o == want, "got": o, "want": want}


def s_shfl(D):
    n = 256; a = ints_as_floats(n, 9)
    p, _ = D.program("warpSum.spv")
    (o,), _ = D.launch(p, "_Z7warpSumPfS_i", [("out", C.c_float, n), ("in", C.c_float, a), ("i32", n)], 1, 256)
    want = [sum(a[(i // 32) * 32:(i // 32) * 32 + 32]) for i in range(n)]
    m1 = bad(o, want)
    q, _ = D.program("warpScan.spv")
    (o2,), _ = D.launch(q, "_Z8warpScanPfS_i", [("out", C.c_float, n), ("in", C.c_float, a), ("i32", n)], 1, 256)
    want2 = [sum(a[(i // 32) * 32: i + 1]) for i in range(n)]
    m2 = bad(o2, want2)
    r, _ = D.program("sel64Off.spv")
    lim = 100
    (o3,), _ = D.launch(r, "_Z7sel64OffPfS_i", [("out", C.c_float, n), ("in", C.c_float, a), ("i32", lim)], 1, 256)
    want3 = [a[4] if i >= lim else a[8] for i in range(n)]
    m3 = bad(o3, want3)
    return {"ok": [m1, m2, m3] == [0, 0, 0], "mismatches": {"warpSum_bfly": m1, "warpScan_up_dp": m2, "selp_u64": m3},
            "checked": "256 lanes each"}


def s_simd(D):
    n = 256; a = rnd_floats(n, 10)
    p, _ = D.program("shflTest.spv")
    (o,), _ = D.launch(p, "_Z8shflTestPfS_i", [("out", C.c_float, n), ("in", C.c_float, a), ("i32", n)], 1, 256)
    m1 = bad(o, [a[(i // 32) * 32] for i in range(n)])
    q, _ = D.program("selpTest.spv"); lim = 200
    (o2,), _ = D.launch(q, "_Z8selpTestPfS_i", [("out", C.c_float, n), ("in", C.c_float, a), ("i32", lim)], 1, 256)
    m2 = bad(o2, [0.0 if i >= lim else a[i] for i in range(n)])
    return {"ok": [m1, m2] == [0, 0], "mismatches": {"shfl_idx_broadcast": m1, "selp_f32_imm": m2}, "checked": "256 lanes each"}


def s_stream(D):
    p, _ = D.program("vectorAdd.spv"); n = 1 << 20
    a, b = rnd_floats(n, 11), rnd_floats(n, 12)
    t0 = time.time()
    mems, outs, ev, k = D.launch(p, "_Z9vectorAddPKfS0_Pfi", [("in", C.c_float, a), ("in", C.c_float, b), ("out", C.c_float, n), ("i32", n)], n // 256, 256, wait=False)
    D.clFlush(D.R.q)
    enqueue_s = time.time() - t0
    (c,), ms = D.finish(mems, outs, ev, k)
    m = bad(c, [F32(x + y) for x, y in zip(a, b)])
    return {"ok": m == 0 and ms > 0, "mismatches": m, "gpu_ms": ms, "enqueue_returned_s": round(enqueue_s, 4),
            "checked": f"{n} elements, async enqueue + event wait"}


def s_isa_cache(D):
    cl, R = D.cl, D.R
    spv = open(os.path.join(HW, "vectorAdd.spv"), "rb").read()
    t0 = time.time(); p, rc, log = R.build(spv); t_il = time.time() - t0
    if p is None:
        return {"ok": False, "error": f"build rc {rc}"}
    size = H.sz()
    cl.check(D.clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, C.sizeof(size), C.byref(size), None), "binary size")
    buf = C.create_string_buffer(size.value)
    ptrs = (C.c_char_p * 1)(C.cast(buf, C.c_char_p))
    cl.check(D.clGetProgramInfo(p, CL_PROGRAM_BINARIES, C.sizeof(ptrs), ptrs, None), "binaries")
    binary = buf.raw[:size.value]
    devs = (H.vp * 1)(D.d); lens = (H.sz * 1)(len(binary)); bins = (C.c_char_p * 1)(binary)
    st, err = H.i32(), H.i32()
    t0 = time.time()
    p2 = D.clCreateProgramWithBinary(R.ctx, 1, devs, lens, bins, C.byref(st), C.byref(err))
    cl.check(err.value, "clCreateProgramWithBinary")
    cl.check(cl.clBuildProgram(p2, 1, devs, b"", None, None), "build from binary")
    t_bin = time.time() - t0
    n = 4096; a, b = rnd_floats(n, 13), rnd_floats(n, 14)
    (c1,), _ = D.launch(p, "_Z9vectorAddPKfS0_Pfi", [("in", C.c_float, a), ("in", C.c_float, b), ("out", C.c_float, n), ("i32", n)], n // 256, 256)
    (c2,), _ = D.launch(p2, "_Z9vectorAddPKfS0_Pfi", [("in", C.c_float, a), ("in", C.c_float, b), ("out", C.c_float, n), ("i32", n)], n // 256, 256)
    want = [F32(x + y) for x, y in zip(a, b)]
    m1, m2 = bad(c1, want), bad(c2, want)
    return {"ok": m1 == 0 and m2 == 0 and len(binary) > 0, "binary_bytes": len(binary),
            "binary_sha256_16": hashlib.sha256(binary).hexdigest()[:16], "il_build_ms": round(t_il * 1e3, 2),
            "binary_load_ms": round(t_bin * 1e3, 2), "mismatches": [m1, m2]}


def s_gemm(D):
    """nvcc-compiled 16x16 shared-memory tiled SGEMM (cuda/sgemm.cu), translated: N = 128, every element vs float64."""
    p, _ = D.program("sgemm.spv"); n = 128
    A, B = rnd_floats(n * n, 15, -1, 1), rnd_floats(n * n, 16, -1, 1)
    (Cm,), ms = D.launch(p, "sgemm", [("in", C.c_float, A), ("in", C.c_float, B), ("out", C.c_float, n * n), ("i32", n)], (n // 16) ** 2, 256)
    worst = 0.0
    for i in range(n):
        Ar = A[i * n:(i + 1) * n]
        for j in range(n):
            t = sum(Ar[k] * B[k * n + j] for k in range(n))
            worst = max(worst, abs(Cm[i * n + j] - t) / max(1.0, abs(t)))
    return {"ok": worst < 1e-5, "max_rel_err_vs_float64": worst, "gpu_ms": ms, "checked": f"{n}x{n}x{n}, all {n*n} elements"}


def s_perf(D):
    """GPU-clock performance gate (family F5): translated vectorAdd vs the hand-written native-quality baseline,
    same N, same buffers, device timestamps; ratio of medians must be <= 2.0."""
    pt, _ = D.program("vectorAdd.spv"); pn, _ = D.program("native_vectorAdd.spv")
    n = 1 << 24; a, b = rnd_floats(n, 17), rnd_floats(n, 18)
    want = None
    tt, tn = [], []
    for rep in range(30):
        for prog, kern, sink in ((pt, "_Z9vectorAddPKfS0_Pfi", tt), (pn, "vectorAdd_native", tn)):
            (c,), ms = D.launch(prog, kern, [("in", C.c_float, a), ("in", C.c_float, b), ("out", C.c_float, n), ("i32", n)], n // 256, 256)
            sink.append(ms)
            if rep == 0:
                if want is None:
                    want = [F32(x + y) for x, y in zip(a, b)]
                if bad(c, want):
                    return {"ok": False, "error": f"{kern} wrong output"}
    med = lambda v: sorted(v)[len(v) // 2]
    ratio = med(tt) / med(tn)
    return {"ok": ratio <= 2.0, "translated_ms_median": round(med(tt), 4), "native_ms_median": round(med(tn), 4),
            "ratio": round(ratio, 3), "gate": "<= 2.0", "runs": 30, "n": n}


SUITES = {"launch": s_launch, "realfat": s_realfat, "compress": s_compress, "multi": s_multi, "loop": s_loop,
          "reduce": s_reduce, "pool": s_pool, "shfl": s_shfl, "simd": s_simd, "stream": s_stream, "isa_cache": s_isa_cache,
          "gemm": s_gemm, "perf": s_perf}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    D = Dev(a.device)
    res = {"device": H.probe(D.cl, D.d), "device_type": a.device,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "suites": {}}
    for name in a.suites.split(","):
        try:
            r = SUITES[name](D)
        except Exception as e:
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
        res["suites"][name] = r
        print(f"{'PASS' if r.get('ok') else 'FAIL'} {name}: " + json.dumps({k: v for k, v in r.items() if k != 'ok'})[:300], flush=True)
    res["passed"] = sum(1 for r in res["suites"].values() if r.get("ok"))
    res["total"] = len(res["suites"])
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "suites_result.json"), "w"), indent=1)
    print(f"== {res['passed']}/{res['total']} suites pass on {res['device']['name'].strip()} ({a.device})")
    return 0 if res["passed"] == res["total"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
