#!/usr/bin/env bash
# rt_test_win: Linux build (check against libcudart_arc here) and Windows build (rt_test_win.exe for the Iris Xe),
# plus the AOT registry + SPIR-V it needs. Run on the Linux host (bb23). Output: hw/rt/{linux,win}/ + hw/rt/MANIFEST.json
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=hw/rt; mkdir -p "$OUT/linux" "$OUT/win" build
python3 - <<'PY'
b = open("fixtures/rt/rt_test_fb1.fatbin", "rb").read()
rows = ",".join(str(x) for x in b)
open("build/rt_test_fb1.c", "w").write(
    "/* generated from fixtures/rt/rt_test_fb1.fatbin */\n"
    f"__attribute__((aligned(8))) const unsigned char rt_test_fb1[{len(b)}] = {{{rows}}};\n")
PY
make -s cudart
gcc -O2 -Wall -Wextra -Werror test/rt_test_win.c build/rt_test_fb1.c -o "$OUT/linux/rt_test_win" -Lhw/shim/lib -l:libcudart.so.12 -l:libcuda.so.1
make -s shim-win
x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -Werror test/rt_test_win.c build/rt_test_fb1.c -o "$OUT/win/rt_test_win.exe" -Lhw/shim/win -l:cudart64_12.dll -static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
rm -f hw/shim/win/libnvcuda.a
# AOT module for this fatbin (same bytes -> same registry key as rt_test's)
cp fixtures/rt/rt_test_fb1.ptx "$OUT/fb1.ptx"
LLVM_BIN=${LLVM_BIN:-/usr/lib/llvm-21/bin}
SPIRV_MAX=$(awk -F= '/^TARGET_SPIRV_MAX/{gsub(/[ \t]/,"",$2);print $2}' targets/iris-xe.mk)
python3 - "$OUT" "$LLVM_BIN" "$SPIRV_MAX" <<'PY'
import hashlib, json, os, sys
sys.path.insert(0, "tools"); import fatbin_registry as F
out, llvm, sm = sys.argv[1:4]
fb = open("fixtures/rt/rt_test_fb1.fatbin", "rb").read()
json.dump({"binary": "fixtures/rt/rt_test_fb1.fatbin", "fatbins": [{"n": 1, "sha256": hashlib.sha256(fb).hexdigest(),
          "bytes": len(fb), "ptx": "fb1.ptx"}]}, open(os.path.join(out, "fatbins.json"), "w"), indent=1)
F.build(out, llvm, sm, os.getcwd(), os.environ.get("OCLOC") or None)   # OCLOC set -> precompiled Iris Xe binary too
f = lambda p: {"bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
m = {p: f(os.path.join(out, p)) for p in ["fb1.spv", "registry.txt", "linux/rt_test_win", "win/rt_test_win.exe"]
     + (["fb1.tgllp.bin"] if os.path.exists(os.path.join(out, "fb1.tgllp.bin")) else [])}
m["reference"] = "evidence/rt1/rt_test_rtx8000_20261210.txt (device-name line aside)"
json.dump(m, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
print(json.dumps({k: v if isinstance(v, str) else v["sha256"][:16] for k, v in m.items()}))
PY
