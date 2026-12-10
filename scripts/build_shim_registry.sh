#!/usr/bin/env bash
# AOT registry for libcuda_arc: every kernel of each PTX module -> ONE SPIR-V module, keyed by sha256 of the exact
# module image a program passes to cuModuleLoadData. Line format:
#   <sha256-of-image> <spv-file> <kernel>=<argkinds> ...      argkinds: p = pointer (.u64), i = int (.u32/.s32), f = .f32
# Hardware-free. Usage: scripts/build_shim_registry.sh [PTX...]   (default: fixtures/shim/shim_kernels.ptx)
set -euo pipefail
cd "$(dirname "$0")/.."
make -s build/spv_interface >/dev/null
SPIRV_MAX=${SPIRV_MAX:-$(awk -F= '/^TARGET_SPIRV_MAX/{gsub(/[ \\t]/,"",$2);print $2}' targets/iris-xe.mk)}   # single source: targets/iris-xe.mk
LLVM_BIN=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}
OUT=hw/shim; mkdir -p "$OUT"; T=$(mktemp -d)
make -s translator/ptx2llvm.bin >/dev/null
: > "$OUT/registry.txt"
for ptx in "${@:-fixtures/shim/shim_kernels.ptx}"; do
  base=$(basename "$ptx" .ptx)
  sigs=$(python3 - "$ptx" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
out = []
for m in re.finditer(r"\.entry\s+(\w+)\s*\((.*?)\)", t, re.S):
    kinds = "".join({"u64": "p", "u32": "i", "s32": "i", "f32": "f"}[k] for k in re.findall(r"\.param\s+\.(\w+)", m.group(2)))
    out.append(f"{m.group(1)}={kinds}")
print(" ".join(out))
PY
)
  lls=()
  for kv in $sigs; do k=${kv%%=*}; ./translator/ptx2llvm.bin "$ptx" "$k" > "$T/$k.ll"; lls+=("$T/$k.ll"); done
  "$LLVM_BIN/llvm-link" -S "${lls[@]}" -o "$T/$base.ll"
  "$LLVM_BIN/opt" -O2 -vectorize-slp=false -vectorize-loops=false -o "$T/$base.opt.ll" "$T/$base.ll" 2>/dev/null
  llvm-spirv --spirv-max-version=$SPIRV_MAX --spirv-ext=+SPV_INTEL_subgroups "$T/$base.opt.ll" -o "$OUT/$base.spv"
  build/spv_interface "$OUT/$base.spv" "$OUT/$base.spv" 2>/dev/null
  spirv-val --target-env spv$SPIRV_MAX "$OUT/$base.spv"
  sha=$(shasum -a 256 "$ptx" 2>/dev/null | cut -d' ' -f1 || sha256sum "$ptx" | cut -d' ' -f1)
  echo "$sha $base.spv $sigs" >> "$OUT/registry.txt"
done
rm -rf "$T"
cat "$OUT/registry.txt"
