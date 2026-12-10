#!/usr/bin/env python3
"""Hardware-free checks of tools/cl_host.py's verdict logic (the GPU path itself is the live gate)."""
import ctypes as C, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import cl_host as H
a = [C.c_float(x * 0.37).value for x in range(1000)]; b = [C.c_float(1 - x * 1.13).value for x in range(1000)]
good = [C.c_float(x + y).value for x, y in zip(a, b)]
bad1 = list(good); bad1[500] += 1.0
fails = 0
def chk(cond, msg):
    global fails
    print(("  ok   " if cond else "  FAIL ") + msg); fails += 0 if cond else 1
chk(H.mismatches(good, a, b) == 0, "exact float32 sums -> 0 mismatches")
chk(H.mismatches(bad1, a, b) == 1, "one corrupted element -> exactly 1 mismatch (the checker can fail)")
r = {"device": "x", "kernel": H.KERNEL, "grid": 4, "block": 256, "gpu_start": 10, "gpu_end": 20, "status": "ok", "artifact_sha256": "s"}
chk(H.receipt_ok(r), "complete receipt accepted")
chk(not H.receipt_ok({k: v for k, v in r.items() if k != "artifact_sha256"}), "receipt missing artifact_sha256 rejected")
chk(not H.receipt_ok({**r, "gpu_end": 5}), "receipt with gpu_end < gpu_start rejected")
sys.exit(1 if fails else 0)
