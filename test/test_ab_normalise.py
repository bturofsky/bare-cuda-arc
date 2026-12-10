#!/usr/bin/env python3
"""Hardware-free: the NVIDIA-side PTX normaliser makes exactly the documented, semantics-preserving rewrites."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import ab_run as A
fails = 0
def chk(c, m):
    global fails
    print(("  ok   " if c else "  FAIL ") + m); fails += 0 if c else 1
dump = open("fixtures/vectorAdd.ptx").read()
n = A.nv_normalise(dump)
chk(n.startswith(".version") and "Fatbin" not in n, "cuobjdump headers dropped, PTX starts at .version")
chk(".target sm_75" in n and "sm_86" not in n, ".target retargeted to sm_75")
r = A.nv_normalise(open("fixtures/suites/shfl_reduce.ptx").read())
chk(len(re.findall(r"shfl\.sync\.(bfly|up)\.b32 [^;]*, 0xffffffff;", r)) == 10 and not re.search(r"shfl\.(up|bfly)\.b32", r),
    "10 pre-Volta shuffles -> shfl.sync full mask, none left")
s = A.nv_normalise(open("fixtures/suites/shfl_sel.ptx").read())
chk("shfl.sync.idx.b32 %f2, %f1, %r6, 31, 0xffffffff;" in s, "shfl.sync without membermask gets 0xffffffff")
chk(".reg .b32 %r<7>;" in s, ".reg %r<6> widened to cover %r6")
d = A.nv_normalise(open("fixtures/suites/dualSum.ptx").read())
chk("add.s64 %rd8, %rd1, 4;" in d and "add.s64 %rd5, %rd3, %rd4;" in d, "add.s64 with an immediate-only 32-bit reg -> immediate; normal adds untouched")
body = lambda t: re.sub(r"\s+", " ", re.sub(r"shfl[^;]*;|\.target[^\n]*|\.reg[^;]*;|add\.s64[^;]*;", "", t[t.find(".version"):]))
chk(body(open("fixtures/suites/blockSum.ptx").read()) == body(A.nv_normalise(open("fixtures/suites/blockSum.ptx").read())),
    "everything else is byte-identical (blockSum)")
sys.exit(1 if fails else 0)
