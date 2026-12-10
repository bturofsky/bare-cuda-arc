#!/usr/bin/env bash
# Milestone-1 fixtures: fixtures/m1/m1_kernels.ptx (nvcc 13.0 -O3 sm_75 from cuda/m1_kernels.cu) -> one SPIR-V per
# kernel in hw/m1/ (translator -> opt -O2 -> llvm-spirv, capped at iris-xe.mk's SPIR-V version -> spirv-val) + MANIFEST.
set -euo pipefail
cd "$(dirname "$0")/.."
LLVM_BIN=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}
SPIRV_MAX=${SPIRV_MAX:-$(awk -F= '/^TARGET_SPIRV_MAX/{gsub(/[ \t]/,"",$2);print $2}' targets/iris-xe.mk)}
export SPIRV_MAX
OUT=hw/m1; mkdir -p "$OUT"; T=$(mktemp -d)
make -s translator/ptx2llvm.bin >/dev/null
for k in k_struct k_local k_2d k_cvt; do
  ./translator/ptx2llvm.bin fixtures/m1/m1_kernels.ptx "$k" > "$T/$k.ll"
  "$LLVM_BIN/opt" -O2 -o "$T/$k.bc" "$T/$k.ll" 2>/dev/null
  llvm-spirv --spirv-max-version="$SPIRV_MAX" --spirv-ext=+SPV_INTEL_subgroups "$T/$k.bc" -o "$OUT/$k.spv"
  spirv-val --target-env "spv$SPIRV_MAX" "$OUT/$k.spv"
done
rm -rf "$T"
python3 - <<'PY'
import hashlib, json, os
d = "hw/m1"
m = {"target": "iris-xe", "spirv_max": os.environ["SPIRV_MAX"], "source": "fixtures/m1/m1_kernels.ptx",
     "ptx_sha256": hashlib.sha256(open("fixtures/m1/m1_kernels.ptx", "rb").read()).hexdigest(), "files": {}}
for f in sorted(os.listdir(d)):
    if f.endswith(".spv"):
        b = open(os.path.join(d, f), "rb").read()
        m["files"][f] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
json.dump(m, open(os.path.join(d, "MANIFEST.json"), "w"), indent=1)
PY
