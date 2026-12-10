#!/usr/bin/env bash
# Build the on-device suite artifacts (hw/suites/) for the Iris Xe live gate — hardware-free.
# Every kernel: PTX -> ptx2llvm -> opt -O2 -> llvm-spirv (SPIR-V <= 1.2, SPV_INTEL_subgroups) -> spirv-val.
# Extra modules: multi.spv (two kernels linked into ONE module) and real/zstd/deflate.spv built end to end from
# nvcc fatbins via arcscan --emit-ptx. Writes hw/suites/MANIFEST.json (sha256, bytes, provenance).
set -euo pipefail
cd "$(dirname "$0")/.."
make -s build/spv_interface >/dev/null
SPIRV_MAX=${SPIRV_MAX:-$(awk -F= '/^TARGET_SPIRV_MAX/{gsub(/[ \\t]/,"",$2);print $2}' targets/iris-xe.mk)}   # single source: targets/iris-xe.mk
export SPIRV_MAX
LLVM_BIN=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}
SPV_FLAGS="--spirv-max-version=$SPIRV_MAX --spirv-ext=+SPV_INTEL_subgroups"
OUT=hw/suites; mkdir -p "$OUT"; T=$(mktemp -d)
make -s translator/ptx2llvm.bin scan/arcscan >/dev/null
build() {  # build NAME PTX KERNEL...
  local name=$1 ptx=$2; shift 2
  local lls=()
  for k in "$@"; do ./translator/ptx2llvm.bin "$ptx" "$k" > "$T/$name.$k.ll"; lls+=("$T/$name.$k.ll"); done
  if [ ${#lls[@]} -gt 1 ]; then "$LLVM_BIN/llvm-link" -S "${lls[@]}" -o "$T/$name.ll"; else cp "${lls[0]}" "$T/$name.ll"; fi
  "$LLVM_BIN/opt" -O2 -vectorize-slp=false -vectorize-loops=false -o "$T/$name.opt.ll" "$T/$name.ll" 2>/dev/null
  llvm-spirv $SPV_FLAGS "$T/$name.opt.ll" -o "$OUT/$name.spv"
  build/spv_interface "$OUT/$name.spv" "$OUT/$name.spv" 2>/dev/null
  spirv-val --target-env spv$SPIRV_MAX "$OUT/$name.spv"
}
S=fixtures/suites
build vectorAdd  fixtures/vectorAdd.ptx _Z9vectorAddPKfS0_Pfi
build multi      $S/vectorAdd_scale.ptx _Z9vectorAddPKfS0_Pfi _Z5scalePffi
build scaleLoop  $S/scaleLoop.ptx _Z9scaleLoopPffi
build blockSum   $S/blockSum.ptx _Z8blockSumPPfS_i
build atomicCount $S/atomicCount.ptx _Z11atomicCountPi
build dualSum    $S/dualSum.ptx _Z7dualSumPf00
build warpSum    $S/shfl_reduce.ptx _Z7warpSumPfS_i
build warpScan   $S/shfl_reduce.ptx _Z8warpScanPfS_i
build sel64Off   $S/shfl_reduce.ptx _Z7sel64OffPfS_i
build shflTest   $S/shfl_sel.ptx _Z8shflTestPfS_i
build selpTest   $S/shfl_sel.ptx _Z8selpTestPfS_i
build sgemm      $S/sgemm.ptx sgemm          # real nvcc 13.0 -O3 output (cuda/sgemm.cu)
# native-quality hand-written baseline for the GPU-clock performance gate (cl_suites perf)
"$LLVM_BIN/opt" -O2 -vectorize-slp=false -vectorize-loops=false -o "$T/native.opt.ll" test/perf_baseline.ll 2>/dev/null
llvm-spirv $SPV_FLAGS "$T/native.opt.ll" -o "$OUT/native_vectorAdd.spv"
build/spv_interface "$OUT/native_vectorAdd.spv" "$OUT/native_vectorAdd.spv" 2>/dev/null
spirv-val --target-env spv$SPIRV_MAX "$OUT/native_vectorAdd.spv"
for fb in real zstd deflate; do
  ./scan/arcscan fixtures/vectorAdd.$fb.fatbin --emit-ptx "$T/$fb.ptx" >/dev/null
  build "fatbin_$fb" "$T/$fb.ptx" _Z9vectorAddPKfS0_Pfi
done
rm -rf "$T"
python3 - <<'PY'
import hashlib, json, os
d = "hw/suites"; m = {"target": "iris-xe", "spirv_max": os.environ["SPIRV_MAX"], "extensions": ["SPV_INTEL_subgroups"], "files": {}}
for f in sorted(os.listdir(d)):
    if f.endswith(".spv"):
        b = open(os.path.join(d, f), "rb").read()
        m["files"][f] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
json.dump(m, open(os.path.join(d, "MANIFEST.json"), "w"), indent=1)
print(f"{len(m['files'])} suite artifacts")
PY
