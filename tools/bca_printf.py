#!/usr/bin/env python3
"""Bare CUDA Arc — host side of device printf: decode the device record buffer and format each record EXACTLY as
NVIDIA's CUDA printf does (the reference is NVIDIA's output, quirks included — docs/PRINTF_DESIGN_20261210.md).

NVIDIA model (characterised on the RTX 8000, CUDA 13.0):
  * nvcc packs vprintf arguments into slots: d/i/u/x/X/o/c and h/hh variants -> 4 bytes; l/ll/z/j/t ints, f/e/g/a
    (float widened to double), s, p -> 8 bytes; each slot aligned to its size; '*' width -> 4-byte int.
  * NVIDIA's device vprintf copies only `D` argument bytes, computed with `hh` conversions sized 0 (an NVIDIA bug):
    its formatter then prints format-string bytes as data. NOT reproduced (see cuda_format).
  * NVIDIA's host formatter walks the nvcc slots over [args[:D] + format bytes]; `%.*` precision is unsupported and
    printed literally without consuming an argument.

Device record (translator, `__bca_abort` buffer): header {u32 flags; u32 cursor; u32 capacity; u32 dropped} then
records {u32 fmt_id; u32 rec_bytes; u32 block_linear; u32 thread_linear; u8 args[A]; u8 str[NS][256]} where A is the
full nvcc-packed size and str[k] holds the k-th %s argument (copied by the device, NUL-terminated; str[k][1] == 1 with
str[k][0] == 0 marks a NULL pointer). fmt_id = FNV-1a 32 of the format bytes before the first NUL."""
import math, re, struct

SPEC = re.compile(rb"%([-+ #0]*)(\*|\d+)?(\.\*|\.\d*)?(hh|h|ll|l|z|j|t|L)?([diouxXcsfFeEgGaAp%])")


def fnv1a(b):
    h = 0x811C9DC5
    for x in b:
        h = ((h ^ x) * 0x01000193) & 0xFFFFFFFF
    return h


def format_table(ptx_text):
    """{fmt_id: bytes} from every module-scope `.global .b8 NAME[N] = {...}` byte array (vprintf formats among them)."""
    t = {}
    for m in re.finditer(r"\n\.global\s+(?:\.align\s+\d+\s+)?\.b8\s+([\w$]+)\[(\d+)\](?:\s*=\s*\{([^}]*)\})?;", ptx_text):
        vals = [int(v, 0) for v in m.group(3).split(",")] if m.group(3) else []
        b = bytes(vals[: int(m.group(2))])
        b = b.split(b"\0", 1)[0]
        t[fnv1a(b)] = b
    return t


def slots(fmt):
    """nvcc argument slots for a format: list of (spec_match | None for '*', size)."""
    out = []
    for m in SPEC.finditer(fmt):
        flags, width, prec, length, conv = m.groups()
        if conv == b"%":
            continue
        if prec == b".*":                   # NVIDIA prints it literally (no argument consumed by the formatter);
            out.append((m, None, "literal"))  # nvcc still packed the precision int + the value: record both slots
            continue
        if width == b"*":
            out.append((m, 4, "star"))
        if conv in b"fFeEgGaAsp" or length in (b"l", b"ll", b"z", b"j", b"t", b"L"):
            out.append((m, 8, "val"))
        else:
            out.append((m, 4, "val"))
    return out


def packed_size(fmt):
    """Full nvcc-packed argument size (what the translator's device code copies)."""
    off = 0
    for m, size, kind in slots(fmt):
        if kind == "literal":
            for s in (4, 8 if m.group(5) in b"fFeEgGaA" else 4):
                off = (off + s - 1) // s * s + s
            continue
        off = (off + size - 1) // size * size + size
    return off


def nvidia_device_size(fmt):
    """D: what NVIDIA's device vprintf copies — the same walk, but `hh` conversions sized 0."""
    off = 0
    for m, size, kind in slots(fmt):
        if kind == "literal":
            for s in (4, 8 if m.group(5) in b"fFeEgGaA" else 4):
                off = (off + s - 1) // s * s + s
            continue
        if kind == "val" and m.group(4) == b"hh":
            continue
        off = (off + size - 1) // size * size + size
    return off


def _fmt_float(spec, v):
    conv = spec[-1]
    if math.isnan(v) or math.isinf(v):
        neg = math.copysign(1.0, v) < 0
        word = "nan" if math.isnan(v) else "inf"
        if conv.isupper():
            word = word.upper()
        sign = "-" if neg else ("+" if "+" in spec[:-1] else (" " if " " in spec[:-1] else ""))
        body = sign + word
        w = re.match(r"%[-+ #0]*(\d*)", spec).group(1)
        w = int(w) if w else 0
        return body.ljust(w) if "-" in spec[1:-1] else body.rjust(w)
    if conv in "aA":
        return _fmt_hexfloat(spec, v)
    return spec % v


def _fmt_hexfloat(spec, v):
    m = re.match(r"%([-+ #0]*)(\d*)(?:\.(\d*))?[aA]", spec)
    flags, width, prec = m.group(1), m.group(2), m.group(3)
    neg = math.copysign(1.0, v) < 0
    v = abs(v)
    if v == 0:
        mant, exp, lead = "", 0, "0"
    else:
        mn, ex = math.frexp(v)                      # v = mn * 2**ex, 0.5 <= mn < 1
        bits = struct.unpack("<Q", struct.pack("<d", v))[0]
        e = (bits >> 52) & 0x7FF; frac = bits & ((1 << 52) - 1)
        if e == 0:                                   # subnormal: glibc prints 0x0.xxxp-1022
            lead, exp = "0", -1022
        else:
            lead, exp = "1", e - 1023
        mant = f"{frac:013x}"
    if prec is not None and prec != "":
        p = int(prec)
        if mant:
            full = int(mant, 16); shift = 52 - 4 * p
            if shift > 0:
                q, r = divmod(full, 1 << shift); half = 1 << (shift - 1)
                if r > half or (r == half and q & 1):
                    q += 1
                if q >> (4 * p) and p >= 0:          # carry into the leading digit
                    q &= (1 << (4 * p)) - 1; lead = str(int(lead) + 1)
                mant = f"{q:0{p}x}" if p else ""
            else:
                mant = mant + "0" * (p - 13)
        else:
            mant = "0" * p
    else:
        mant = mant.rstrip("0")
    body = f"0x{lead}" + (f".{mant}" if mant or "#" in flags else "") + f"p{exp:+d}"
    if spec[-1] == "A":
        body = body.upper()
    sign = "-" if neg else ("+" if "+" in flags else (" " if " " in flags else ""))
    body = sign + body
    w = int(width) if width else 0
    return body.ljust(w) if "-" in flags else body.rjust(w)


def cuda_format(fmt, args, strings):
    """Format one record as NVIDIA does. args = nvcc-packed bytes (full); strings = [bytes|None] for each %s."""
    # NVIDIA mis-sizes records containing `hh` conversions (nvidia_device_size) and then prints bytes of its own
    # format string as argument data, with no consistent layout past the copied bytes (probes in docs/PRINTF_DESIGN).
    # We do NOT reproduce that bug: every record is formatted from its full nvcc-packed arguments, so `hh` formats
    # print the values actually passed (a documented, deliberate difference); all other formats match NVIDIA exactly.
    view = args + b"\0" * 64
    out, pos, off, si = b"", 0, 0, 0

    def take(size):
        nonlocal off
        off = (off + size - 1) // size * size
        b = view[off: off + size].ljust(size, b"\0"); off += size
        return b
    for m in SPEC.finditer(fmt):
        out += fmt[pos: m.start()]; pos = m.end()
        flags, width, prec, length, conv = m.groups()
        if conv == b"%":
            out += b"%"; continue
        if prec == b".*":
            out += m.group(0); continue
        spec = "%" + (flags or b"").decode() + ("" if width in (None, b"*") else width.decode()) + (prec or b"").decode()
        if width == b"*":
            spec = "%" + (flags or b"").decode() + str(struct.unpack("<i", take(4))[0]) + (prec or b"").decode()
        c = chr(conv[0])
        if c in "fFeEgGaA":
            v = struct.unpack("<d", take(8))[0]
            out += _fmt_float(spec + c, v).encode()
        elif c == "s":
            raw = take(8)                         # the pointer slot (content comes from the device copy)
            s = strings[si] if si < len(strings) else b"(bca: missing %s copy)"
            si += 1
            s = b"(null)" if s is None else s
            if prec:
                p = int(prec[1:] or b"0"); s = s[:p]
            w = int(width) if width and width != b"*" else 0
            out += s.ljust(w) if b"-" in (flags or b"") else s.rjust(w)
        elif c == "p":
            p = struct.unpack("<Q", take(8))[0]
            out += (b"(nil)" if p == 0 else (spec + "x").replace("%", "%#", 1).encode() % p) if True else b""
        elif c == "c":
            v = struct.unpack("<I", take(4))[0] & 0xFF
            w = int(spec[1:].lstrip("-+ #0") or 0) if spec[1:].lstrip("-+ #0").isdigit() else 0
            ch = bytes([v])
            out += ch.ljust(w) if "-" in spec else ch.rjust(w)
        else:
            big = length in (b"l", b"ll", b"z", b"j", b"t")
            raw = take(8 if big else 4)
            signed = c in "di"
            if big:
                v = struct.unpack("<q" if signed else "<Q", raw)[0]
            else:
                v = struct.unpack("<I", raw)[0]
                if length == b"hh":
                    v &= 0xFF; v = v - 256 if signed and v > 127 else v
                elif length == b"h":
                    v &= 0xFFFF; v = v - 65536 if signed and v > 32767 else v
                elif signed:
                    v = v - (1 << 32) if v >= 1 << 31 else v
            out += (spec + ("d" if c in "diu" else c)).encode() % v if c != "u" else (spec + "d").encode() % v
    out += fmt[pos:]
    return out


def decode(buf, table):
    """All records of a device buffer -> NVIDIA-identical text, ordered by (block, thread, record offset)."""
    flags, cursor, capacity, dropped = struct.unpack_from("<4I", buf, 0)
    recs, off = [], 16
    end = 16 + min(cursor, capacity)
    while off + 16 <= end:
        fid, rb, blk, thr = struct.unpack_from("<4I", buf, off)
        if rb < 16 or off + rb > end:
            break
        fmt = table.get(fid)
        if fmt is None:
            text = b"(bca: unknown printf format %08x)\n" % fid
        else:
            A = packed_size(fmt)
            ns = sum(1 for m in SPEC.finditer(fmt) if m.group(5) == b"s" and m.group(3) != b".*")
            args = buf[off + 16: off + 16 + A]
            strs = []
            for k in range(ns):
                slot = buf[off + 16 + A + 256 * k: off + 16 + A + 256 * (k + 1)]
                strs.append(None if slot[0] == 0 and slot[1] == 1 else slot.split(b"\0", 1)[0])
            text = cuda_format(fmt, args, strs)
        recs.append(((blk, thr, off), text))
        off += rb
    out = b"".join(t for _, t in sorted(recs))
    if dropped:
        out += b"(bca: %d printf bytes dropped: buffer full)\n" % dropped
    return out
