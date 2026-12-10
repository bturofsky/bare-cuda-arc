#!/usr/bin/env python3
"""Survey: run every .entry of every extracted ggml-cuda PTX module through bare-cuda-arc's ptx2llvm translator.
usage: ptx_survey.py <ptx_dir> <ptx2llvm.bin> <out.json>"""
import collections, concurrent.futures as cf, json, os, re, subprocess, sys

ptx_dir, tr, out = sys.argv[1:4]
jobs = []
for fn in sorted(os.listdir(ptx_dir)):
    t = open(os.path.join(ptx_dir, fn), errors="replace").read()
    for m in re.finditer(r"\.entry\s+([\w$]+)\s*\(", t):
        jobs.append((fn, m.group(1)))


def run(job):
    fn, k = job
    try:
        p = subprocess.run([tr, os.path.join(ptx_dir, fn), k], capture_output=True, text=True, timeout=60)
        return fn, k, p.returncode, p.stderr.strip().splitlines()[-1][:200] if p.stderr.strip() else ""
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
