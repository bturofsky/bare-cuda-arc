#!/usr/bin/env python3
"""Survey: run every .entry of every extracted ggml-cuda PTX module through bare-cuda-arc's ptx2llvm translator.
usage: ptx_survey.py <ptx_dir> <ptx2llvm.bin> <out.json>"""
import collections, concurrent.futures as cf, json, os, re, subprocess, sys

ptx_dir, tr, out = sys.argv[1:4]
# --validate OPT LLVM_SPIRV SPIRV_VAL: a kernel counts as translated only if its IR also optimises, converts to SPIR-V
# and passes spirv-val (translation alone once counted kernels whose IR was invalid)
VAL = sys.argv[5:8] if len(sys.argv) >= 8 and sys.argv[4] == "--validate" else None
jobs = []
for fn in sorted(os.listdir(ptx_dir)):
    t = open(os.path.join(ptx_dir, fn), errors="replace").read()
    for m in re.finditer(r"\.entry\s+([\w$]+)\s*\(", t):
        jobs.append((fn, m.group(1)))


def run(job):
    fn, k = job
    try:
        p = subprocess.run([tr, os.path.join(ptx_dir, fn), k], capture_output=True, timeout=120)
        err = p.stderr.decode(errors="replace").strip()
        if p.returncode != 0 or not VAL:
            return fn, k, p.returncode, err.splitlines()[-1][:200] if err else ""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            ll, bc, spv = (os.path.join(d, x) for x in ("k.ll", "k.bc", "k.spv"))
            open(ll, "wb").write(p.stdout)
            for stage, cmd in (("opt", [VAL[0], "-O2", "-vectorize-slp=false", "-vectorize-loops=false", ll, "-o", bc]),
                               ("llvm-spirv", [VAL[1], "--spirv-max-version=1.5", "--spirv-ext=+SPV_INTEL_subgroups", bc, "-o", spv]),
                               ("spv_interface", [os.path.join(os.path.dirname(os.path.abspath(tr)), "..", "build", "spv_interface"), spv, spv]),
                               ("spirv-val", [VAL[2], "--target-env", "spv1.5", spv])):
                q = subprocess.run(cmd, capture_output=True, timeout=600)
                if q.returncode != 0:
                    msg = (q.stderr or q.stdout).decode(errors="replace").strip().splitlines()
                    msg = [m for m in msg if "warning" not in m.lower()] or msg
                    return fn, k, 3, f"{stage}: " + (msg[0][:180] if msg else f"exit {q.returncode}")
        return fn, k, 0, ""
    except subprocess.TimeoutExpired:
        return fn, k, -9, "timeout"


res = list(cf.ThreadPoolExecutor(max_workers=32).map(run, jobs))
ok = [r for r in res if r[2] == 0]
reasons = collections.Counter()
for r in res:
    if r[2] != 0:
        msg = re.sub(r"%\w+\d*", "%r", r[3])                       # fold register names
        msg = re.sub(r"(unsupported PTX opcode: )(\S+)", lambda m: m.group(1) + m.group(2), msg)
        reasons[msg[:120]] += 1
mods_all_ok = sum(1 for fn in {r[0] for r in res} if all(x[2] == 0 for x in res if x[0] == fn))
summary = {"modules": len({r[0] for r in res}), "kernels": len(res), "kernels_translated": len(ok),
           "modules_fully_translated": mods_all_ok, "top_failures": reasons.most_common(40)}
json.dump({"summary": summary, "per_kernel": res}, open(out, "w"))
print(json.dumps(summary, indent=1))
