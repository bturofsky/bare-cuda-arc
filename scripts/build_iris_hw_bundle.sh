#!/usr/bin/env bash
# Build the phase-2 hardware bundle for the Iris Xe live gate (hw/iris-xe/):
#   vectorAdd.spv         current translator (tid.x -> get_local_id), TARGET=iris-xe profile
#   vectorAdd_prefix.spv  current translator with only tid.x -> global id (the 98a1b0d bug, isolated) — R4, must FAIL
#                         on a multi-work-group launch
#   MANIFEST.json         sha256 + byte size + provenance of both
# Hardware-free; needs only the AOT toolchain (make doctor).
set -euo pipefail
cd "$(dirname "$0")/.."
make -s build/spv_interface >/dev/null
SPIRV_MAX=${SPIRV_MAX:-$(awk -F= '/^TARGET_SPIRV_MAX/{gsub(/[ \\t]/,"",$2);print $2}' targets/iris-xe.mk)}   # single source: targets/iris-xe.mk
export SPIRV_MAX
LLVM_BIN=${LLVM_BIN:-/opt/homebrew/opt/llvm/bin}
make -s TARGET=iris-xe aot >/dev/null
cp build/iris-xe/vectorAdd.spv hw/iris-xe/vectorAdd.spv
T=$(mktemp -d)
# R4 control: TODAY's translator with ONLY the tid.x lowering reverted to the global id, so the index bug is the
# single difference from vectorAdd.spv (an older translator would also differ in BuiltIn width and crash instead).
sed -e 's/"%tid.x") ? "_Z12get_local_idj"/"%tid.x") ? "_Z13get_global_idj"/' \
    -e 's/^\(  sb_put(&hdr, "declare spir_func i64 @_Z12get_local_idj(i32)\\n");\)$/\1 sb_put(\&hdr, "declare spir_func i64 @_Z13get_global_idj(i32)\\n");/' \
    translator/ptx2llvm.c > "$T/ptx2llvm.c"
[ "$(diff translator/ptx2llvm.c "$T/ptx2llvm.c" | grep -c '^>')" = 2 ] && grep -q '"%tid.x") ? "_Z13get_global_idj"' "$T/ptx2llvm.c" \
  && grep -q 'declare spir_func i64 @_Z13get_global_idj' "$T/ptx2llvm.c" || { echo "R4 patch did not apply"; exit 1; }
cp translator/ptx2llvm_main.c "$T/"
${CC:-cc} -O2 -std=c11 -o "$T/ptx2llvm.bin" "$T/ptx2llvm.c" "$T/ptx2llvm_main.c"
"$T/ptx2llvm.bin" fixtures/vectorAdd.ptx _Z9vectorAddPKfS0_Pfi > "$T/v.ll"
"$LLVM_BIN/opt" -O2 -vectorize-slp=false -vectorize-loops=false -o "$T/v.opt.ll" "$T/v.ll" 2>/dev/null
llvm-spirv --spirv-max-version=$SPIRV_MAX "$T/v.opt.ll" -o hw/iris-xe/vectorAdd_prefix.spv
build/spv_interface "hw/iris-xe/vectorAdd_prefix.spv" "hw/iris-xe/vectorAdd_prefix.spv" 2>/dev/null
spirv-val --target-env spv$SPIRV_MAX hw/iris-xe/vectorAdd.spv
spirv-val --target-env spv$SPIRV_MAX hw/iris-xe/vectorAdd_prefix.spv
rm -rf "$T"
python3 - <<'PY'
import hashlib, json, os
d = "hw/iris-xe"; m = {"target": "iris-xe", "spirv_max": os.environ["SPIRV_MAX"], "kernel": "_Z9vectorAddPKfS0_Pfi", "files": {}}
for f, prov in (("vectorAdd.spv", "translator HEAD (tid.x -> get_local_id)"),
                ("vectorAdd_prefix.spv", "translator HEAD with ONLY tid.x reverted to the global id — must FAIL multi-group (R4)")):
    b = open(os.path.join(d, f), "rb").read()
    m["files"][f] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "provenance": prov}
json.dump(m, open(os.path.join(d, "MANIFEST.json"), "w"), indent=1)
print(json.dumps(m, indent=1))
PY
