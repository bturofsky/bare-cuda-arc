#!/usr/bin/env python3
"""Bare CUDA Arc — device printf A/B: the RTX 8000's own printf output vs Bare CUDA Arc's (device record buffer +
host formatter, tools/bca_printf.py).

  python tools/pf_ab.py run --backend cuda --out ref.txt                  # NVIDIA: CUDA's printf, stdout captured
  python tools/pf_ab.py run --backend opencl --device cpu|gpu --out bca.txt
  python tools/pf_ab.py compare ref.txt bca.txt    # k_printf section byte-exact; k_printf_mt as a sorted line set

Same PTX (fixtures/pf/pf_kernels.ptx from cuda/pf_kernels.cu, nvcc 13.0 -O3 sm_75) on both sides."""
import argparse, ctypes as C, math, os, struct, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PTX = os.path.join(ROOT, "fixtures/pf/pf_kernels.ptx")
F = [3.14159265, -2.5, 1234.5678, 0.0625, 6.02214e23, -1.0e-7, 0.0001234, 1.5e10,
     math.inf, -math.inf, math.nan, -0.0, 1e-40, 1.4e-45]
IV = [-42, 2147483647, -294967296, 123456789, 0xABCD]
MT_GRID, MT_BLOCK = 3, 4
MT_IV = [i * 7 - 5 for i in range(MT_GRID * MT_BLOCK)]
FB, IB, MB = struct.pack(f"<{len(F)}f", *F), struct.pack(f"<{len(IV)}i", *IV), struct.pack(f"<{len(MT_IV)}i", *MT_IV)
SECTIONS = [("k_printf", [("in", FB), ("in", IB), ("i32", 1)], 1, 1), ("k_printf_mt", [("in", MB)], MT_GRID, MT_BLOCK)]


def capture_stdout(fn):
    """Run fn with the process's fd 1 redirected to a file (CUDA writes device printf there at sync points)."""
    sys.stdout.flush()
    tmp = tempfile.TemporaryFile()
    saved = os.dup(1); os.dup2(tmp.fileno(), 1)
    try:
        fn()
    finally:
        C.CDLL(None).fflush(None)
        os.dup2(saved, 1); os.close(saved)
    tmp.seek(0)
    return tmp.read()


def run_cuda():
    sys.path.insert(0, HERE)
    import m1_ab
    m1_ab.PTX = PTX
    cu = m1_ab.Cuda()
    out = b""
    for name, args, g, b in SECTIONS:
        out += f"=== {name}\n".encode()
        out += capture_stdout(lambda: cu.run(name, args, (g, 1), (b, 1)))
    return out, cu.name


def run_opencl(device):
    sys.path.insert(0, HERE)
    import m1_ab, subprocess
    m1_ab.SET = "pf"; m1_ab.ABORT_KERNELS = {"k_printf", "k_printf_mt"}
    I = m1_ab.Intel(device)
    I.abort_bytes = 16 + (1 << 20)
    cli = os.path.join(ROOT, "build", "bca_printf") + (".exe" if os.name == "nt" else "")          # the C decoder/formatter (shim/bca_printf.c)
    if not os.path.exists(cli):
        subprocess.run(["make", "-s", "-C", ROOT, "build/bca_printf"], check=True)
    out = b""
    for name, args, g, b in SECTIONS:
        out += f"=== {name}\n".encode()
        I.run(name, args, (g, 1), (b, 1))
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(I.last_abort_buffer); path = f.name
        out += subprocess.run([cli, path, PTX], capture_output=True, check=True).stdout
        os.unlink(path)
    return out, I.name


# Documented deliberate differences (docs/PRINTF_DESIGN: NVIDIA mis-sizes `hh` records and prints bytes of its own
# format string): NVIDIA's line -> the line Bare CUDA Arc prints (the values actually passed). Nothing else may differ.
KNOWN_NVIDIA_HH_BUG = {b"short/char: -42 -1 10240 CUs": b"short/char: -42 -1 10240 CUD"}


def compare(a, b):
    A, B = open(a, "rb").read().split(b"=== "), open(b, "rb").read().split(b"=== ")
    ok = True
    for sa, sb in zip(A[1:], B[1:]):
        name = sa.split(b"\n", 1)[0].decode()
        la, lb = sa.split(b"\n", 1)[1], sb.split(b"\n", 1)[1]
        if name == "k_printf_mt":
            same = sorted(la.splitlines()) == sorted(lb.splitlines())
        else:
            fixed = b"\n".join(KNOWN_NVIDIA_HH_BUG.get(x, x) for x in la.split(b"\n"))
            same = fixed == lb
            nbug = sum(1 for x in la.split(b"\n") if x in KNOWN_NVIDIA_HH_BUG)
            if same and fixed != la:
                print(f"    documented NVIDIA hh-bug line(s) compared against the passed values: {nbug}")
        ok &= same
        print(f"  {'IDENTICAL' if same else 'DIFFER   '} {name}: {len(la)} / {len(lb)} bytes")
        if not same:
            for x, y in zip(la.splitlines(), lb.splitlines()):
                if x != y:
                    print(f"    ref: {x!r}\n    bca: {y!r}")
    if len(A) != len(B):
        ok = False
    print("ALL PRINTF OUTPUT IDENTICAL" if ok else "NOT IDENTICAL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--backend", choices=["cuda", "opencl"], required=True)
    r.add_argument("--device", choices=["cpu", "gpu"], default="gpu"); r.add_argument("--out", required=True)
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "compare":
        sys.exit(compare(a.a, a.b))
    text, dev = run_cuda() if a.backend == "cuda" else run_opencl(a.device)
    open(a.out, "wb").write(text)
    print(f"{a.backend} on {dev.strip()}: {len(text)} bytes -> {a.out}")
