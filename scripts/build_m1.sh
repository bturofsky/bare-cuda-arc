#!/usr/bin/env bash
# Milestone-1 fixtures: fixtures/$SET/${SET}_kernels.ptx (nvcc 13.0 -O3 sm_75 from cuda/m1_kernels.cu) -> one SPIR-V per
# kernel in hw/m1/ (translator -> opt -O2 -> llvm-spirv, capped at iris-xe.mk's SPIR-V version -> spirv-val) + MANIFEST.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s build/spv_interface >/dev/null
LLVM_BIN=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}
SPIRV_MAX=${SPIRV_MAX:-$(awk -F= '/^TARGET_SPIRV_MAX/{gsub(/[ \t]/,"",$2);print $2}' targets/iris-xe.mk)}
export SPIRV_MAX
SET=${1:-m1}; shift || true
KERNELS=${*:-k_struct k_local k_2d k_cvt}
OUT=hw/$SET; mkdir -p "$OUT"; T=$(mktemp -d)
make -s translator/ptx2llvm.bin >/dev/null
for k in $KERNELS; do
  ./translator/ptx2llvm.bin fixtures/$SET/${SET}_kernels.ptx "$k" > "$T/$k.ll"
  "$LLVM_BIN/opt" -O2 -vectorize-slp=false -vectorize-loops=false -o "$T/$k.bc" "$T/$k.ll" 2>/dev/null
  llvm-spirv --spirv-max-version="$SPIRV_MAX" --spirv-ext=+SPV_INTEL_subgroups "$T/$k.bc" -o "$OUT/$k.spv"
  build/spv_interface "$OUT/$k.spv" "$OUT/$k.spv" 2>/dev/null
  spirv-val --target-env "spv$SPIRV_MAX" "$OUT/$k.spv"
done
rm -rf "$T"
SET=$SET python3 - <<'PY'
import hashlib, json, os
d = "hw/" + os.environ["SET"]
m = {"target": "iris-xe", "spirv_max": os.environ["SPIRV_MAX"], "source": f"fixtures/{os.environ['SET']}/{os.environ['SET']}_kernels.ptx",
     "ptx_sha256": hashlib.sha256(open(f"fixtures/{os.environ['SET']}/{os.environ['SET']}_kernels.ptx", "rb").read()).hexdigest(), "files": {}}
for f in sorted(os.listdir(d)):
    if f.endswith(".spv"):
        b = open(os.path.join(d, f), "rb").read()
        m["files"][f] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
json.dump(m, open(os.path.join(d, "MANIFEST.json"), "w"), indent=1)
PY
