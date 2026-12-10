#!/usr/bin/env python3
"""Bare CUDA Arc — phase 2 hardware gate host (suite 1). Pure stdlib + ctypes against the vendor OpenCL ICD
(OpenCL.dll on Windows, libOpenCL.so on Linux): the official API path, no interception, nothing installed.

  python cl_host.py probe                       device facts (IL versions, memory, EUs, subgroups, extensions)
  python cl_host.py run --spv vectorAdd.spv [--prefix-spv vectorAdd_prefix.spv] [--out DIR]
      suite 1: clCreateProgramWithIL -> build -> launch vectorAdd over N = 1,000,003 elements (many work-groups,
      N not a multiple of the work-group size), compare EVERY element against CPU truth. Red controls:
        R1 corrupt one host-side element after readback -> the checker must report exactly 1 mismatch
        R2 wrong _ntid_x (2x the real work-group size) -> must produce mismatches (blockDim-as-data is load-bearing)
        R3 truncated SPIR-V -> must be refused (build error, process abort, or no creatable kernel); intact module accepted
        R4 (optional, --prefix-spv) the pre-2026-12-10 artifact (tid.x -> get_global_id) must FAIL on multi-group
           launches — the translator bug the fix removed, shown on hardware
      Every launch writes one provenance receipt line (A1 contract):
        {device, kernel, grid, block, gpu_start, gpu_end, status, artifact_sha256}
      and the receipts are validated before any verdict is printed.
Exit 0 only if the PASS launch matches on every element and every red control behaves.
"""
import ctypes as C, hashlib, json, os, random, struct, sys, time

CL_SUCCESS = 0
CL_DEVICE_TYPE_CPU, CL_DEVICE_TYPE_GPU = 1 << 1, 1 << 2
CL_DEVICE_NAME, CL_DEVICE_VENDOR, CL_DRIVER_VERSION, CL_DEVICE_VERSION = 0x102B, 0x102C, 0x102D, 0x102F
CL_DEVICE_IL_VERSION, CL_DEVICE_MAX_COMPUTE_UNITS, CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x105B, 0x1002, 0x1004
CL_DEVICE_GLOBAL_MEM_SIZE, CL_DEVICE_MAX_MEM_ALLOC_SIZE, CL_DEVICE_EXTENSIONS = 0x101F, 0x1010, 0x1030
CL_DEVICE_SUB_GROUP_SIZES_INTEL = 0x4108
CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE = 0x1093, 1 << 1
CL_MEM_WRITE_ONLY, CL_MEM_READ_ONLY, CL_MEM_COPY_HOST_PTR = 1 << 1, 1 << 2, 1 << 5
CL_PROGRAM_BUILD_LOG = 0x1183
CL_PROFILING_COMMAND_START, CL_PROFILING_COMMAND_END = 0x1282, 0x1283
KERNEL = "_Z9vectorAddPKfS0_Pfi"

vp, sz, u32, u64, i32 = C.c_void_p, C.c_size_t, C.c_uint32, C.c_uint64, C.c_int32


def load_cl():
    names = ["OpenCL.dll"] if os.name == "nt" else ["libOpenCL.so.1", "libOpenCL.so",
                                                      "/System/Library/Frameworks/OpenCL.framework/OpenCL"]
    for n in names:
        try:
            return C.CDLL(n)
        except OSError:
            continue
    raise OSError("no OpenCL ICD loader found (" + ", ".join(names) + ")")


class CL:
    def __init__(self):
        L = self.L = load_cl()
        sig = {
            "clGetPlatformIDs": (i32, [u32, C.POINTER(vp), C.POINTER(u32)]),
            "clGetDeviceIDs": (i32, [vp, u64, u32, C.POINTER(vp), C.POINTER(u32)]),
            "clGetDeviceInfo": (i32, [vp, u32, sz, vp, C.POINTER(sz)]),
            "clCreateContext": (vp, [vp, u32, C.POINTER(vp), vp, vp, C.POINTER(i32)]),
            "clCreateProgramWithIL": (vp, [vp, vp, sz, C.POINTER(i32)]),
            "clBuildProgram": (i32, [vp, u32, C.POINTER(vp), C.c_char_p, vp, vp]),
            "clGetProgramBuildInfo": (i32, [vp, vp, u32, sz, vp, C.POINTER(sz)]),
            "clCreateKernel": (vp, [vp, C.c_char_p, C.POINTER(i32)]),
            "clCreateBuffer": (vp, [vp, u64, sz, vp, C.POINTER(i32)]),
            "clSetKernelArg": (i32, [vp, u32, sz, vp]),
            "clEnqueueNDRangeKernel": (i32, [vp, vp, u32, C.POINTER(sz), C.POINTER(sz), C.POINTER(sz), u32, vp, C.POINTER(vp)]),
            "clEnqueueReadBuffer": (i32, [vp, vp, u32, sz, sz, vp, u32, vp, vp]),
            "clFinish": (i32, [vp]),
            "clGetEventProfilingInfo": (i32, [vp, u32, sz, vp, C.POINTER(sz)]),
            "clReleaseMemObject": (i32, [vp]), "clReleaseKernel": (i32, [vp]), "clReleaseProgram": (i32, [vp]),
            "clReleaseEvent": (i32, [vp]), "clReleaseCommandQueue": (i32, [vp]), "clReleaseContext": (i32, [vp]),
        }
        for name, (res, args) in sig.items():
            f = getattr(L, name, None)
            if f is not None:
                f.restype, f.argtypes = res, args
            setattr(self, name, f)
        f = getattr(L, "clCreateCommandQueueWithProperties", None)
        if f is not None:
            f.restype, f.argtypes = vp, [vp, vp, C.POINTER(u64), C.POINTER(i32)]
        self.clCreateCommandQueueWithProperties = f

    def check(self, rc, what):
        if rc != CL_SUCCESS:
            raise RuntimeError(f"{what} failed: OpenCL error {rc}")

    def gpu(self, dtype=CL_DEVICE_TYPE_GPU):
        n = u32()
        self.check(self.clGetPlatformIDs(0, None, C.byref(n)), "clGetPlatformIDs(count)")
        plats = (vp * n.value)()
        self.check(self.clGetPlatformIDs(n.value, plats, None), "clGetPlatformIDs")
        for p in plats:
            nd = u32()
            if self.clGetDeviceIDs(p, dtype, 0, None, C.byref(nd)) != CL_SUCCESS or nd.value == 0:
                continue
            devs = (vp * nd.value)()
            self.check(self.clGetDeviceIDs(p, dtype, nd.value, devs, None), "clGetDeviceIDs")
            for d in devs:
                if "intel" in self.info_str(d, CL_DEVICE_VENDOR).lower():
                    return d
        raise RuntimeError("no Intel OpenCL device of the requested type found")

    def info_raw(self, d, param):
        n = sz()
        if self.clGetDeviceInfo(d, param, 0, None, C.byref(n)) != CL_SUCCESS:
            return None
        buf = C.create_string_buffer(n.value)
        if self.clGetDeviceInfo(d, param, n.value, buf, None) != CL_SUCCESS:
            return None
        return buf.raw[:n.value]

    def info_str(self, d, param):
        r = self.info_raw(d, param)
        return r.rstrip(b"\0").decode(errors="replace") if r else ""

    def info_int(self, d, param, fmt):
        r = self.info_raw(d, param)
        return struct.unpack(fmt, r[:struct.calcsize(fmt)])[0] if r else None


def probe(cl, d):
    sgs = cl.info_raw(d, CL_DEVICE_SUB_GROUP_SIZES_INTEL)
    return {"name": cl.info_str(d, CL_DEVICE_NAME), "vendor": cl.info_str(d, CL_DEVICE_VENDOR),
            "driver": cl.info_str(d, CL_DRIVER_VERSION), "device_version": cl.info_str(d, CL_DEVICE_VERSION),
            "il_version": cl.info_str(d, CL_DEVICE_IL_VERSION),
            "compute_units": cl.info_int(d, CL_DEVICE_MAX_COMPUTE_UNITS, "<I"),
            "max_work_group_size": cl.info_int(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, "<Q"),
            "global_mem_bytes": cl.info_int(d, CL_DEVICE_GLOBAL_MEM_SIZE, "<Q"),
            "max_alloc_bytes": cl.info_int(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, "<Q"),
            "subgroup_sizes": list(struct.unpack(f"<{len(sgs)//8}Q", sgs)) if sgs else None,
            "has_cl_khr_il_program": "cl_khr_il_program" in cl.info_str(d, CL_DEVICE_EXTENSIONS),
            "has_cl_intel_subgroups": "cl_intel_subgroups" in cl.info_str(d, CL_DEVICE_EXTENSIONS)}


class Runner:
    def __init__(self, cl, d):
        self.cl, self.d = cl, d
        err = i32()
        devs = (vp * 1)(d)
        self.ctx = cl.clCreateContext(None, 1, devs, None, None, C.byref(err)); cl.check(err.value, "clCreateContext")
        props = (u64 * 3)(CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0)
        self.q = cl.clCreateCommandQueueWithProperties(self.ctx, d, props, C.byref(err))
        cl.check(err.value, "clCreateCommandQueueWithProperties")
        self.name = cl.info_str(d, CL_DEVICE_NAME)

    def build(self, spv_bytes):
        """Returns (program, error_code, build_log). error_code 0 = success."""
        cl, err = self.cl, i32()
        buf = C.create_string_buffer(spv_bytes, len(spv_bytes))
        prog = cl.clCreateProgramWithIL(self.ctx, buf, len(spv_bytes), C.byref(err))
        if err.value != CL_SUCCESS or not prog:
            return None, err.value or -9999, "clCreateProgramWithIL rejected the module"
        devs = (vp * 1)(self.d)
        rc = cl.clBuildProgram(prog, 1, devs, b"", None, None)
        n = sz(); cl.clGetProgramBuildInfo(prog, self.d, CL_PROGRAM_BUILD_LOG, 0, None, C.byref(n))
        logb = C.create_string_buffer(max(n.value, 1)); cl.clGetProgramBuildInfo(prog, self.d, CL_PROGRAM_BUILD_LOG, n.value, logb, None)
        if rc != CL_SUCCESS:
            cl.clReleaseProgram(prog)
            return None, rc, logb.value.decode(errors="replace")[:2000]
        return prog, 0, logb.value.decode(errors="replace")[:500]

    def vector_add(self, prog, a, b, n, wg, ntid_x, artifact_sha):
        cl, err = self.cl, i32()
        k = cl.clCreateKernel(prog, KERNEL.encode(), C.byref(err)); cl.check(err.value, "clCreateKernel")
        nbytes = 4 * n
        A = (C.c_float * n)(*a); B = (C.c_float * n)(*b); out = (C.c_float * n)()
        ba = cl.clCreateBuffer(self.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nbytes, A, C.byref(err)); cl.check(err.value, "buf a")
        bb = cl.clCreateBuffer(self.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nbytes, B, C.byref(err)); cl.check(err.value, "buf b")
        bc = cl.clCreateBuffer(self.ctx, CL_MEM_WRITE_ONLY, nbytes, None, C.byref(err)); cl.check(err.value, "buf c")
        for i, m in enumerate((ba, bb, bc)):
            h = vp(m); cl.check(cl.clSetKernelArg(k, i, C.sizeof(vp), C.byref(h)), f"arg {i}")
        nn, nt = i32(n), u32(ntid_x)
        cl.check(cl.clSetKernelArg(k, 3, 4, C.byref(nn)), "arg n")
        cl.check(cl.clSetKernelArg(k, 4, 4, C.byref(nt)), "arg _ntid_x")
        groups = (n + wg - 1) // wg
        gsz, lsz, ev = (sz * 1)(groups * wg), (sz * 1)(wg), vp()
        rc = cl.clEnqueueNDRangeKernel(self.q, k, 1, None, gsz, lsz, 0, None, C.byref(ev))
        status = "ok" if rc == CL_SUCCESS else f"enqueue_error_{rc}"
        t0 = t1 = None
        if rc == CL_SUCCESS:
            cl.check(cl.clFinish(self.q), "clFinish")
            cl.check(cl.clEnqueueReadBuffer(self.q, bc, 1, 0, nbytes, out, 0, None, None), "read c")
            s, e = u64(), u64()
            cl.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, C.byref(s), None)
            cl.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, C.byref(e), None)
            t0, t1 = s.value, e.value
            cl.clReleaseEvent(ev)
        for m in (ba, bb, bc):
            cl.clReleaseMemObject(m)
        cl.clReleaseKernel(k)
        receipt = {"device": self.name, "kernel": KERNEL, "grid": groups, "block": wg, "ntid_x_arg": ntid_x,
                   "gpu_start": t0, "gpu_end": t1, "status": status, "artifact_sha256": artifact_sha}
        return list(out), receipt


def mismatches(got, a, b):
    """Count elements where got != a+b (float32 sum computed through the same float type -> exact)."""
    bad = 0
    for g, x, y in zip(got, a, b):
        if g != C.c_float(x + y).value:
            bad += 1
    return bad


def receipt_ok(r):
    keys = ("device", "kernel", "grid", "block", "gpu_start", "gpu_end", "status", "artifact_sha256")
    return all(k in r for k in keys) and (r["status"] != "ok" or (isinstance(r["gpu_start"], int) and r["gpu_end"] >= r["gpu_start"]))


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "run"])
    ap.add_argument("--spv")
    ap.add_argument("--prefix-spv")
    ap.add_argument("--n", type=int, default=1_000_003)
    ap.add_argument("--wg", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", default=".")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu",
                    help="cpu = Intel's CPU OpenCL runtime (functional pre-check off the Iris Xe; NOT the hardware gate)")
    a = ap.parse_args(argv)
    cl = CL()
    d = cl.gpu(CL_DEVICE_TYPE_CPU if a.device == "cpu" else CL_DEVICE_TYPE_GPU)
    res = {"probe": probe(cl, d), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if a.cmd == "probe":
        print(json.dumps(res, indent=1)); return 0
    if not cl.clCreateProgramWithIL:
        print(json.dumps({**res, "error": "clCreateProgramWithIL not exported by this OpenCL loader"})); return 2
    os.makedirs(a.out, exist_ok=True)
    rnd = random.Random(a.seed)
    A = [rnd.uniform(-1000, 1000) for _ in range(a.n)]
    B = [rnd.uniform(-1000, 1000) for _ in range(a.n)]
    A = [C.c_float(x).value for x in A]; B = [C.c_float(x).value for x in B]
    R = Runner(cl, d)
    spv = open(a.spv, "rb").read(); sha = hashlib.sha256(spv).hexdigest()
    receipts = []
    prog, rc, log = R.build(spv)
    res["build"] = {"rc": rc, "log": log, "spv_bytes": len(spv), "sha256": sha}
    if prog is None:
        res["verdict"] = "BUILD FAILED"; print(json.dumps(res, indent=1)); return 1
    # PASS launch
    got, rec = R.vector_add(prog, A, B, a.n, a.wg, a.wg, sha); receipts.append(rec)
    res["pass_launch"] = {"n": a.n, "groups": rec["grid"], "wg": a.wg, "mismatches": mismatches(got, A, B),
                          "gpu_ms": None if rec["gpu_start"] is None else (rec["gpu_end"] - rec["gpu_start"]) / 1e6}
    # R1 checker can fail
    got2 = list(got); i = a.n // 2; got2[i] = got2[i] + 1.0
    res["R1_corrupt_one"] = {"mismatches": mismatches(got2, A, B)}
    # R2 wrong blockDim-as-data
    got3, rec3 = R.vector_add(prog, A, B, a.n, a.wg, 2 * a.wg, sha); receipts.append(rec3)
    res["R2_wrong_ntid_x"] = {"mismatches": mismatches(got3, A, B)}
    R.cl.clReleaseProgram(prog)
    # R3 truncated module must be rejected. Runtimes differ in WHERE they refuse it: an error code at build, an abort
    # of the whole process, or a "successful" build of the readable prefix that exposes no kernel (Intel's CPU runtime
    # on SPIR-V 1.4: build rc 0, clCreateKernel -46). Any of the three counts as rejected; a kernel that can be
    # created from the truncated image does not. Probed in a child process. Control: the SAME probe on the intact
    # module must ACCEPT it, otherwise "rejected" would be a constant.
    import subprocess, tempfile
    def probe_module(blob):
        with tempfile.NamedTemporaryFile(suffix=".spv", delete=False) as tf:
            tf.write(blob); path = tf.name
        child = ("import sys, ctypes as C; sys.path.insert(0, %r); import cl_host as H; cl = H.CL(); "
                 "d = cl.gpu(%d); R = H.Runner(cl, d); p, rc, log = R.build(open(%r, 'rb').read()); kr = 'n/a'\n"
                 "if rc == 0:\n e = C.c_int32(0); cl.clCreateKernel(p, H.KERNEL.encode(), C.byref(e)); kr = e.value\n"
                 "print(rc, kr)"
                 % (os.path.dirname(os.path.abspath(__file__)), CL_DEVICE_TYPE_CPU if a.device == "cpu" else CL_DEVICE_TYPE_GPU, path))
        cp = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=300)
        os.unlink(path)
        last = cp.stdout.strip().splitlines()[-1].split() if cp.stdout.strip() else []
        build_rc = int(last[0]) if last and last[0].lstrip("-").isdigit() else None
        kernel_rc = int(last[1]) if len(last) > 1 and last[1].lstrip("-").isdigit() else None
        if build_rc is None:
            return {"build_rc": f"process exit {cp.returncode}", "kernel_rc": None, "rejected": cp.returncode != 0,
                    "stage": "process", "stderr_tail": cp.stderr[-200:]}
        rejected = build_rc != 0 or kernel_rc != 0
        return {"build_rc": build_rc, "kernel_rc": kernel_rc, "rejected": rejected,
                "stage": "build" if build_rc != 0 else ("kernel" if kernel_rc != 0 else "accepted")}
    res["R3_truncated_spv"] = probe_module(spv[: len(spv) // 2])
    res["R3_truncated_spv"]["control_intact_accepted"] = not probe_module(spv)["rejected"]
    # R4 pre-fix artifact on hardware
    if a.prefix_spv:
        pspv = open(a.prefix_spv, "rb").read(); psha = hashlib.sha256(pspv).hexdigest()
        pprog, prc, plog = R.build(pspv)
        if pprog is not None:
            got4, rec4 = R.vector_add(pprog, A, B, a.n, a.wg, a.wg, psha); receipts.append(rec4)
            res["R4_prefix_artifact"] = {"mismatches": mismatches(got4, A, B), "sha256": psha}
            R.cl.clReleaseProgram(pprog)
        else:
            res["R4_prefix_artifact"] = {"build_rc": prc, "log": plog[:300]}
    with open(os.path.join(a.out, "receipts.jsonl"), "w") as f:
        for r in receipts:
            f.write(json.dumps(r) + "\n")
    res["receipts_valid"] = all(receipt_ok(r) for r in receipts) and len(receipts) >= 2
    ok = (res["pass_launch"]["mismatches"] == 0 and res["R1_corrupt_one"]["mismatches"] == 1
          and res["R2_wrong_ntid_x"]["mismatches"] > 0 and res["R3_truncated_spv"]["rejected"] and res["R3_truncated_spv"]["control_intact_accepted"]
          and res["receipts_valid"]
          and ("R4_prefix_artifact" not in res or res["R4_prefix_artifact"].get("mismatches", 1) > 0))
    where = "Intel GPU hardware" if a.device == "gpu" else "Intel CPU OpenCL runtime (functional pre-check, not the GPU gate)"
    res["device_type"] = a.device
    res["verdict"] = f"PASS — CUDA kernel executed on {where}, every element verified" if ok else "FAIL"
    with open(os.path.join(a.out, "suite1_result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
