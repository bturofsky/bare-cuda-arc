#!/usr/bin/env python3
"""512^3 SGEMM truth check for the A/B records: float64 truth (numpy) and NVIDIA cuBLAS (torch fp32 on CUDA) on the
same seeded inputs as tools/ab_run.py case sgemm_512, vs the recorded RTX 8000 and Intel outputs.
  python tools/gemm_truth.py nv.json intel.json      (needs numpy; torch+CUDA for the cuBLAS arm)"""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_run as A
n = 512
a = np.array(A.rf(n * n, 12, -1.0, 1.0), dtype=np.float32).reshape(n, n)
b = np.array(A.rf(n * n, 13, -1.0, 1.0), dtype=np.float32).reshape(n, n)
truth = a.astype(np.float64) @ b.astype(np.float64)
arms = {}
for path in sys.argv[1:]:
    d = json.load(open(path)); w = bytes.fromhex(d["cases"]["sgemm_512"]["words"])
    arms[f"{d['backend']} on {d['device'].strip()}"] = np.frombuffer(w, dtype=np.float32).reshape(n, n)
try:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    arms["cuBLAS (torch fp32) on " + torch.cuda.get_device_name(0)] = (torch.from_numpy(a).cuda() @ torch.from_numpy(b).cuda()).cpu().numpy()
except Exception as e:
    print("cuBLAS arm unavailable:", e)
print(f"float64 truth: sum {truth.sum():.6f}")
for k, v in arms.items():
    err = np.abs(v.astype(np.float64) - truth)
    print(f"{k}: sum {v.astype(np.float64).sum():.6f}  max_abs_err {err.max():.3e}  max_rel_err {(err / np.maximum(1, np.abs(truth))).max():.3e}")
