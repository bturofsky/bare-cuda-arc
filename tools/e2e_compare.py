#!/usr/bin/env python3
"""Compare two tools/llama_greedy.c outputs (reference = RTX 8000 / NVIDIA libraries, candidate = Bare CUDA Arc).

  python3 tools/e2e_compare.py REF.txt CAND.txt

Reports, per step: token equal?, top-1 logit difference, top-5 set agreement, relative logit-l2 difference; and the
first divergent step (after it the two runs condition on different tokens, so later steps are not comparable).
Exit 0 only if every step's token matches. Bitwise logit equality is NOT expected: cuBLAS vs our GEMM and NVIDIA's
approximate intrinsics differ in the last bits (sections 28, 2c), so logits are reported as MEASURED differences."""
import re, sys


def parse(path):
    steps, prompt = [], None
    for line in open(path):
        if line.startswith("prompt_tokens"):
            prompt = line.split(":", 1)[1].split()
        m = re.match(r"step (\d+) token (\d+) top5 (.*?) max (\S+) l2 (\S+) fnv (\S+) piece \"(.*)\"", line)
        if m:
            top = [(int(a), float(b)) for a, b in (t.split(":") for t in m.group(3).split())]
            steps.append(dict(i=int(m.group(1)), tok=int(m.group(2)), top=top, l2=float(m.group(5)), fnv=m.group(6), piece=m.group(7)))
    return prompt, steps


def main():
    (pa, a), (pb, b) = parse(sys.argv[1]), parse(sys.argv[2])
    if pa != pb:
        print("prompt tokens differ:", pa, pb); return 2
    n = min(len(a), len(b))
    if n == 0:
        print(f"no comparable steps (reference {len(a)}, candidate {len(b)})"); return 2
    first_div = None
    worst = 0.0
    for k in range(n):
        x, y = a[k], b[k]
        same = x["tok"] == y["tok"]
        d1 = abs(x["top"][0][1] - y["top"][0][1])
        overlap = len({t for t, _ in x["top"]} & {t for t, _ in y["top"]})
        rel = abs(x["l2"] - y["l2"]) / max(x["l2"], 1e-9)
        if first_div is None:
            worst = max(worst, d1)
        print(f"step {k:2d} tok {x['tok']:6d} {'==' if same else '!='} {y['tok']:6d}  top1 dlogit {d1:.6f}  top5 overlap {overlap}/5"
              f"  l2 rel {rel:.2e}  bitwise {'yes' if x['fnv'] == y['fnv'] else 'no'}  {x['piece']!r}|{y['piece']!r}")
        if not same and first_div is None:
            first_div = k
    text_a = "".join(s["piece"] for s in a[:n]); text_b = "".join(s["piece"] for s in b[:n])
    print(f"reference: {text_a!r}\ncandidate: {text_b!r}")
    print(f"steps compared {n}; first divergence: {first_div if first_div is not None else 'none'}; "
          f"max top-1 logit difference before divergence: {worst:.6f}")
    return 0 if first_div is None and len(a) == len(b) else 1


if __name__ == "__main__":
    sys.exit(main())
