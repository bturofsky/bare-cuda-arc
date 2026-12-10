import struct, sys, math, itertools; sys.path.insert(0, "tools"); import m1_ab as M
cs = M.cases(); name, args, g, b, _ = cs[1]
A = struct.unpack(f"<{len(args[1][1]) // 2}e", args[1][1]); Bt = struct.unpack(f"<{len(args[2][1]) // 2}e", args[2][1])
C = struct.unpack(f"<{len(args[3][1]) // 4}f", args[3][1])
raw = M._bins("/tmp/m4_nv.json")[1]; nv = struct.unpack(f"<{len(raw) // 4}f", raw)
f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
def rnd(v, mode):
    if v == 0: return 0.0
    mm, ee = math.frexp(abs(v)); s = mm * 2 ** 24
    q = math.floor(s) if mode == "rz" else (round(s) if mode == "rne" else (math.floor(s) if v > 0 else math.ceil(s)))
    return math.copysign(q / 2 ** 24 * 2.0 ** ee, v)
def tsum(terms, keep, signed_floor, c_in_emax, mode):
    nz = [x for x in terms if x != 0.0]
    if not nz: return 0.0
    pool = nz if c_in_emax else ([x for x in terms[1:] if x != 0.0] or nz)
    emax = max(math.frexp(x)[1] for x in pool)
    S = 0
    for x in nz:
        y = x * 2.0 ** (keep - emax)
        S += math.floor(y) if signed_floor else (int(y))
    v = S * 2.0 ** (emax - keep)
    return rnd(v, mode)
res = []
for keep, sf, cie, mode in itertools.product((25, 26), (False, True), (True, False), ("rz", "rne")):
    same = tot = 0
    for blk in range(32):
        for r in range(16):
            for n in range(8):
                acc = C[blk * 128 + r * 8 + n]
                prods = [A[blk * 128 + r * 8 + k] * Bt[blk * 64 + n * 8 + k] for k in range(8)]
                v = f32(tsum([acc] + prods, keep, sf, cie, mode))
                tot += 1; same += v == nv[blk * 128 + r * 8 + n]
    res.append((same, tot, keep, sf, cie, mode))
for s, t2, k, sf, cie, m in sorted(res, reverse=True)[:6]:
    print(f"{s}/{t2}  keep={k} {'floor(signed)' if sf else 'trunc|x|'} {'c in emax' if cie else 'emax from products'} final={m}")
print("--- mismatches (keep=25, trunc|x|, c in emax, rz)")
shown = 0; ulps = {}
key = lambda f: (lambda i: i if i >= 0 else -(i + 2**31))(struct.unpack("<i", struct.pack("<f", f))[0])
for blk in range(32):
    for r in range(16):
        for n in range(8):
            acc = C[blk * 128 + r * 8 + n]
            prods = [A[blk * 128 + r * 8 + k] * Bt[blk * 64 + n * 8 + k] for k in range(8)]
            v = f32(tsum([acc] + prods, 25, False, True, "rz")); w = nv[blk * 128 + r * 8 + n]
            if v != w:
                d = key(w) - key(v); ulps[d] = ulps.get(d, 0) + 1
                if shown < 6:
                    shown += 1
                    exps = [math.frexp(x)[1] for x in [acc] + prods if x]
                    print(f"  nv={w!r} model={v!r} d={d} ulp  c={acc:.6g} emax={max(exps)} exp-spread={max(exps)-min(exps)} negs={sum(x<0 for x in prods)}")
print("ulp difference histogram:", dict(sorted(ulps.items())))
