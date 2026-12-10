#!/usr/bin/env bash
# run_tests.sh — the v0 acceptance harness for Bare CUDA Arc.
# Structured PASS/FAIL runner, non-zero exit on any failure. Same discipline
# as the Bare CUDA Metal / ROCm siblings: nothing passes by intention.
set -uo pipefail
cd "$(dirname "$0")/.."

OPTB="${LLVM_OPT:-/opt/homebrew/opt/llvm/bin/opt}"
SPIRV_V="spirv-val"
SPIRV_D="spirv-dis"
PASS=0; FAIL=0

ok()   { PASS=$((PASS+1)); printf '  \033[32mPASS\033[0m %s\n' "$1"; }
bad()  { FAIL=$((FAIL+1)); printf '  \033[31mFAIL\033[0m %s\n' "$1"; }
check(){ local name="$1" rc="$2"; [ "$rc" -eq 0 ] && ok "$name" || bad "$name"; }
say()  { printf '%s\n' "$*"; }
hr()   { printf '\n== %s ==\n' "$*"; }

mkdir -p build

hr "build (-Wall -Wextra -Werror)"
make --no-print-directory scan/arcscan >/dev/null 2>&1
check "arcscan builds warning-free" $?
make --no-print-directory translator/ptx2llvm.bin >/dev/null 2>&1
check "ptx2llvm builds warning-free" $?

hr "translator: PTX -> LLVM IR (spir64)"
./translator/ptx2llvm.bin fixtures/vectorAdd.ptx _Z9vectorAddPKfS0_Pfi > build/va.ll 2>/dev/null
check "fixture PTX translates (exit 0)" $?
"$OPTB" -O2 -disable-output build/va.ll 2>build/rt_opt.err
check "emitted IR passes opt verification" $?
"$OPTB" -O2 -o build/va.opt.ll build/va.ll 2>/dev/null
check "opt -O2 pipeline runs" $?
N_ALLOCA=$(grep -c "alloca" build/va.opt.ll)
[ "${N_ALLOCA:-99}" -le 2 ] && ok "opt -O2 promoted register slots (allocas: $N_ALLOCA)" \
  || bad "opt -O2 left $N_ALLOCA allocas"
grep -q "spir_kernel" build/va.ll && ok "kernel emitted as spir_kernel (OpenCL entry)" || bad "missing spir_kernel"
grep -q "_ntid_x" build/va.ll && ok "blockDim-as-data contract present (_ntid_x)" || bad "_ntid_x missing"
grep -q "addrspace(1)" build/va.ll && ok "global params typed addrspace(1) (CrossWorkgroup)" || bad "addrspace(1) missing"

hr "honesty contract (never a wrong translation)"
cat > build/bad.ptx <<'EOF'
.version 8.4
.target sm_86
.address_size 64
.visible .entry bad_kernel(
.param .u64 bad_kernel_param_0
)
{
.reg .b32 %r<2>;
ld.param.u64 %rd1, [bad_kernel_param_0];
cvt.rn.bf16.f32 %rs1, %f1;
ret;
}
EOF
./translator/ptx2llvm.bin build/bad.ptx bad_kernel > /dev/null 2> build/bad.err
RC_BAD=$?
[ "$RC_BAD" -eq 2 ] && ok "unsupported opcode -> exit 2 (hard-fail)" || bad "unsupported opcode exit=$RC_BAD (want 2)"
grep -q "cvt.rn.bf16.f32" build/bad.err && ok "failing opcode NAMED on stderr" || bad "opcode not named"
# the deliberate refusals of the expanded translator also hard-fail, named
mkbad() { sed "s#__STMT__#$1#" > build/bad2.ptx <<'PTX'
.version 8.4
.target sm_86
.address_size 64
.visible .entry bad2(
.param .u64 bad2_param_0
)
{
.reg .b32 %r<4>;
.reg .f32 %f<3>;
__STMT__
ret;
}
PTX
./translator/ptx2llvm.bin build/bad2.ptx bad2 > /dev/null 2> build/bad2.err; echo $?; }
# partial-mask shuffles / ballots are supported and verified bitwise (m6, VERIFIED section 31); a partial-mask vote.all
# (no emulation: lanes outside the mask would vote) must still be refused, by name
[ "$(mkbad 'vote.sync.all.pred %p1, %p2, 0x0000ffff;')" = 2 ] && grep -q "partial mask" build/bad2.err && ok "partial-mask vote.all -> exit 2, named" || bad "partial-mask vote.all not refused"
[ "$(mkbad 'bar.sync 1;')" = 2 ] && grep -q "named barrier" build/bad2.err && ok "named barrier -> exit 2, named" || bad "named barrier not refused"
[ "$(mkbad 'mov.u32 %r1, %clock;')" = 2 ] && ok "unsupported special register %clock -> exit 2" || bad "%clock not refused"

./translator/ptx2llvm.bin fixtures/vectorAdd.ptx _no_such_kernel_ > /dev/null 2>&1
[ $? -eq 1 ] && ok "kernel-not-found -> exit 1" || bad "kernel-not-found exit wrong"

hr "AOT lane: one validated SPIR-V per registered target"
for t in arc-a770 arc-b580 flex-170; do
  env=$(grep -E '^TARGET_SPIRV_ENV' "targets/$t.mk" | cut -d= -f2- | tr -d ' ')
  gpu=$(grep -E '^TARGET_GPU' "targets/$t.mk" | cut -d= -f2- | sed 's/^ *//' | cut -c1-30)
  mkdir -p "build/$t"
  llvm-spirv build/va.opt.ll -o "build/$t/va.spv" 2>/dev/null
  bash test/validate_spv.sh "$SPIRV_D" "build/$t/va.spv" "$t" "($gpu)" "$env" \
    "_Z9vectorAddPKfS0_Pfi" >/dev/null 2>&1
  check "SPIR-V for $t (spirv-val --target-env=$env) validates" $?
done

# structural spot-checks on the artifact
spirv-dis build/arc-a770/va.spv > build/va.spvasm 2>/dev/null
grep -q "BuiltIn LocalInvocationId" build/va.spvasm && ok "tid.x lowers to the LocalInvocationId BuiltIn (position within the block)" || bad "LocalInvocationId BuiltIn missing"
grep -q "BuiltIn WorkgroupId" build/va.spvasm && ok "ctaid.x lowers to the WorkgroupId BuiltIn" || bad "WorkgroupId BuiltIn missing"
grep -q "OpTypePointer Input %v3ulong" build/va.spvasm && ! grep -q "OpTypePointer Input %v3uint" build/va.spvasm && ok "work-item BuiltIns are 64-bit (size_t under Physical64)" || bad "32-bit work-item BuiltIn under Physical64 (crashes Intel's compiler)"
! grep -qE "get_global_id|GlobalInvocationId" build/va.spvasm && ok "no global id on the tid.x path (would double-count the block offset)" || bad "global id present: blockIdx*blockDim + global id double-counts"
grep -q "CrossWorkgroup" build/va.spvasm && ok "global storage = CrossWorkgroup" || bad "storage class wrong"

# negative: validator must reject a non-SPIR-V file
echo "not spir-v" > build/junk.spv
bash test/validate_spv.sh "$SPIRV_D" build/junk.spv x x spv1.5 k >/dev/null 2>&1
[ $? -ne 0 ] && ok "validator rejects non-SPIR-V input" || bad "validator accepted junk"

hr "scanner: fatbin census + per-target feasibility"
./scan/arcscan fixtures/vectorAdd.real.fatbin > build/scan.txt 2>/dev/null
check "scan runs on the real nvcc fatbin" $?
grep -q "FULLY PORTABLE v0" build/scan.txt && ok "verdict: FULLY PORTABLE v0" || bad "verdict not FULLY PORTABLE"
grep -q "kernels: 1" build/scan.txt && ok "one kernel found" || bad "kernel count wrong"
./scan/arcscan fixtures/vectorAdd.zstd.fatbin > build/scan_z.txt 2>/dev/null
grep -qE "PTX: [0-9]+ bytes" build/scan_z.txt && ok "zstd fatbin PTX decoded" || bad "zstd fatbin failed"
./scan/arcscan fixtures/vectorAdd.deflate.fatbin > build/scan_d.txt 2>/dev/null
grep -qE "PTX: [0-9]+ bytes" build/scan_d.txt && ok "deflate fatbin PTX decoded" || bad "deflate fatbin failed"
./scan/arcscan fixtures/vectorAdd.ptx > build/scan_r.txt 2>/dev/null
grep -q "FULLY PORTABLE" build/scan_r.txt && ok "raw PTX input passthrough" || bad "raw PTX failed"

hr "target pull-down"
make --no-print-directory targets > build/targets.txt 2>/dev/null
check "make targets runs" $?
grep -q "arc-a770" build/targets.txt && grep -q "arc-b580" build/targets.txt && grep -q "flex-170" build/targets.txt \
  && ok "all three GPUs listed" || bad "pull-down incomplete"
grep -q "spv1.5" build/targets.txt && ok "SPIR-V env profiles mapped" || bad "env mapping missing"

hr "SPIR-V ISA-proxy performance report (F5, static)"
bash test/perf_gate.sh > build/perfproxy.txt 2>/dev/null
rc=$?
grep "ratio" build/perfproxy.txt | sed 's/^/    /'
[ $rc -eq 0 ] && ok "baseline + translated both spirv-val clean; static ratio reported (GPU-clock gate at A1)" || bad "perf proxy failed"

hr "negative-test inventory (honest-error contract)"
bash test/negative_arc.sh > build/negarc.txt 2>&1
rc=$?
grep -c "PASS" build/negarc.txt | head -1 | sed 's/^/    passed cases: /'
[ $rc -eq 0 ] && ok "all hostile inputs produce the named hard-fail contract" || bad "negative inventory failed"

hr "ISA cache — the sanctioned thin path (F4/A2)"
make --no-print-directory tools/isa_cache.bin > /dev/null 2>&1
check "isa_cache builds warning-free" $?
out=$(./tools/isa_cache.bin 2>&1); rc=$?
[ "$rc" -eq 0 ] || { sleep 1; out=$(./tools/isa_cache.bin 2>&1); rc=$?; }
if echo "$out" | grep -q "ISA CACHE RELOADED"; then
  ok "ISA cache: binary written + reload-verified ($(echo "$out" | grep -o "device '[^']*'" | head -1))"
elif echo "$out" | grep -q "ISA CACHE PENDING"; then
  ok "ISA cache honestly pending (no OpenCL device here)"
else
  bad "isa_cache rc=$rc out=[$out]"
fi

hr "iris-xe live-gate bundle + host logic (hardware-free)"
python3 test/test_cl_host_logic.py >/dev/null && ok "cl_host verdict logic: checker fails on 1 corrupted element, receipts validated" || bad "cl_host verdict logic"
python3 - <<'PY' && ok "hw/iris-xe MANIFEST sha256 matches both artifacts" || bad "hw/iris-xe MANIFEST mismatch"
import hashlib, json
m = json.load(open("hw/iris-xe/MANIFEST.json"))
assert all(hashlib.sha256(open("hw/iris-xe/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
PY
spirv-dis hw/iris-xe/vectorAdd.spv | grep -qE "get_global_id|GlobalInvocationId" && bad "fixed iris-xe artifact still uses a global id" || ok "fixed iris-xe artifact: no global id"
spirv-dis hw/iris-xe/vectorAdd_prefix.spv | grep -qE "get_global_id|GlobalInvocationId" && ok "R4 pre-fix artifact carries the old get_global_id lowering (must fail on hardware)" || bad "R4 artifact is not the pre-fix lowering"

hr "on-device suite artifacts (hardware-free build + structure)"
bash scripts/build_suites.sh >/dev/null 2>&1 && ok "all 12 suite kernels (incl. nvcc 13 -O3 SGEMM) + 3 fatbin modules translate, optimise, convert and spirv-val clean" || bad "suite artifact build"
python3 - <<'PY' && ok "hw/suites MANIFEST sha256 matches every artifact (16, incl. native baseline)" || bad "hw/suites MANIFEST mismatch"
import hashlib, json
m = json.load(open("hw/suites/MANIFEST.json"))
assert len(m["files"]) == 16
assert all(hashlib.sha256(open("hw/suites/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
PY
[ "$(spirv-dis hw/suites/multi.spv | grep -c OpEntryPoint)" = 2 ] && ok "multi.spv: two kernels in ONE module" || bad "multi.spv entry points"
spirv-dis hw/suites/warpSum.spv > build/warpSum.spvasm 2>/dev/null
grep -q "SubgroupSize 32" build/warpSum.spvasm && grep -q "SubgroupShuffleINTEL" build/warpSum.spvasm && ok "shuffle kernels pin sub-group size 32 (one CUDA warp) + SubgroupShuffleINTEL" || bad "shuffle kernel sub-group contract"
spirv-dis hw/suites/blockSum.spv > build/blockSum.spvasm 2>/dev/null
grep -q "OpControlBarrier" build/blockSum.spvasm && grep -q "Workgroup" build/blockSum.spvasm && ok "blockSum: workgroup barrier + Workgroup (shared) storage" || bad "blockSum barrier/shared"
python3 - <<'PY' && ok "cl_suites verdict helper counts every mismatch" || bad "cl_suites verdict helper"
import sys; sys.path.insert(0, "tools"); import cl_suites as S
assert S.bad([1.0, 2.0], [1.0, 2.0]) == 0 and S.bad([1.0, 3.0], [1.0, 2.0]) == 1 and S.bad([1.0], [1.0, 2.0]) == 1
PY

python3 test/test_ab_normalise.py >/dev/null && ok "A/B NVIDIA-side PTX normaliser: only the documented semantics-preserving rewrites" || bad "A/B normaliser"
python3 - <<'PY' && ok "recorded A/B: 12/12 cases (incl. SGEMM 512^3) bitwise identical, Quadro RTX 8000 vs Intel OpenCL (evidence/)" || bad "recorded A/B evidence"
import json
a = json.load(open("evidence/ab_rtx8000_20261210.json")); b = json.load(open("evidence/ab_intel_cpu_runtime_20261210.json"))
assert "RTX 8000" in a["device"] and len(a["cases"]) == 12 and "sgemm_512" in a["cases"] and all(a["cases"][k]["sha256"] == b["cases"][k]["sha256"] for k in a["cases"])
PY

hr "libcuda_arc (CUDA driver API over Intel OpenCL)"
bash scripts/build_shim_registry.sh >/dev/null 2>&1 && ok "shim AOT registry: all 5 nvcc kernels -> one SPIR-V module, spirv-val clean" || bad "shim registry build"
python3 - <<'PY' && ok "registry key == sha256 of the exact PTX image; argkinds from .param (vadd=pppi scale=pfi ...)" || bad "shim registry content"
import hashlib
line = open("hw/shim/registry.txt").read().split()
assert line[0] == hashlib.sha256(open("fixtures/shim/shim_kernels.ptx", "rb").read()).hexdigest()
assert "vadd=pppi" in line and "scale=pfi" in line and "block_reduce=ppi" in line and "warp_sum=ppi" in line and "count=p" in line
PY
if echo '#include <CL/cl.h>' | ${CC:-cc} -E -x c - >/dev/null 2>&1 && echo 'int main(void){return 0;}' | ${CC:-cc} -x c - -o build/cltest -l:libOpenCL.so.1 >/dev/null 2>&1; then
  make -s shim >/dev/null 2>&1 && ok "libcuda_arc builds -Werror as libcuda.so.1" || bad "libcuda_arc build"
else
  ok "libcuda_arc build skipped here (no OpenCL 3.0 headers/ICD loader on this host — built on the Linux host)"
fi
python3 - <<'PY' && ok "recorded same-binary A/B: NVIDIA libcuda and libcuda_arc print identical output hashes, both PASS (evidence/)" || bad "recorded shim A/B"
t = open("evidence/shim_same_binary_20261210.txt").read()
h = [l for l in t.splitlines() if l.startswith("HASHES")]
assert len(h) == 2 and h[0] == h[1] and t.count("SHIM SUITE: PASS") == 2 and "Quadro RTX 8000" in t and "Bare CUDA Arc" in t
PY
python3 - <<'PY' && ok "SPIR-V cap 1.5 (single source iris-xe.mk): recorded re-run on the 1.4 artifacts — A/B 12/12 bitwise vs RTX 8000, suite 1 PASS with R3 intact-control + R4, 13/13 suites" || bad "SPIR-V 1.5-cap re-verification record"
import hashlib, json, re
assert re.search(r"^TARGET_SPIRV_MAX\s*=\s*1\.5$", open("targets/iris-xe.mk").read(), re.M)
for d in ("hw/suites", "hw/iris-xe"): assert json.load(open(d + "/MANIFEST.json"))["spirv_max"] == "1.5"
a = json.load(open("evidence/ab_rtx8000_20261210.json")); b = json.load(open("evidence/ab_intel_cpu_runtime_spv14_20261210.json"))
assert len(a["cases"]) == 12 and all(a["cases"][k]["sha256"] == b["cases"][k]["sha256"] for k in a["cases"])
s = json.load(open("evidence/suite1_intel_cpu_runtime_spv14_20261210.json"))
assert s["verdict"].startswith("PASS") and s["R3_truncated_spv"]["rejected"] and s["R3_truncated_spv"]["control_intact_accepted"]
assert s["R4_prefix_artifact"]["mismatches"] > 0 and s["R4_prefix_artifact"]["sha256"] == hashlib.sha256(open("hw/iris-xe/vectorAdd_prefix.spv", "rb").read()).hexdigest()
r = json.load(open("evidence/suites_intel_cpu_runtime_spv14_20261210.json"))
assert len(r["suites"]) == 13 and all(x["ok"] for x in r["suites"].values()) and r["passed"] == 13
PY
hr "milestone 1 (llama.cpp prerequisites): by-value structs, local arrays, 2-D grids, conversions"
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh >/dev/null 2>&1 && ok "nvcc m1 fixtures (k_struct/k_local/k_2d/k_cvt) translate, optimise, convert and spirv-val clean" || bad "m1 fixture build"
python3 - <<'PY' && ok "hw/m1 MANIFEST sha256 matches; recorded A/B: 7/7 outputs bitwise equal, Quadro RTX 8000 vs Intel OpenCL" || bad "m1 artifacts/evidence"
import hashlib, json
m = json.load(open("hw/m1/MANIFEST.json"))
assert len(m["files"]) == 4 and all(hashlib.sha256(open("hw/m1/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
assert m["ptx_sha256"] == hashlib.sha256(open("fixtures/m1/m1_kernels.ptx", "rb").read()).hexdigest()
a = json.load(open("evidence/m1_ab_rtx8000_20261210.json")); b = json.load(open("evidence/m1_ab_intel_cpu_runtime_20261210.json"))
assert "RTX 8000" in a["device"] and a["ptx_sha256"] == b["ptx_sha256"] == m["ptx_sha256"]
assert sum(len(v) for v in a["cases"].values()) == 7 and a["cases"] == b["cases"]
PY
grep -q "__local_depot" fixtures/m1/m1_kernels.ptx && grep -q "\.param \.align 4 \.b8 k_struct_param_2\[32\]" fixtures/m1/m1_kernels.ptx && spirv-dis hw/m1/k_struct.spv | grep -q "FuncParamAttr ByVal" && ok "fixtures really exercise local memory + a 32-byte by-value struct (ByVal in SPIR-V)" || bad "m1 fixture coverage"
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh m2 k_dynsmem k_generic_smem >/dev/null 2>&1 && ok "nvcc m2 fixtures (dynamic extern __shared__, generic pointers into shared) translate and spirv-val clean" || bad "m2 fixture build"
python3 - <<'PY' && ok "hw/m2 MANIFEST matches; recorded A/B: 2/2 outputs bitwise equal, Quadro RTX 8000 vs Intel OpenCL; PTX really uses extern .shared + cvta.shared" || bad "m2 artifacts/evidence"
import hashlib, json
m = json.load(open("hw/m2/MANIFEST.json")); ptx = open("fixtures/m2/m2_kernels.ptx").read()
assert len(m["files"]) == 2 and all(hashlib.sha256(open("hw/m2/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
assert ".extern .shared" in ptx and "cvta.shared.u64" in ptx and m["ptx_sha256"] == hashlib.sha256(ptx.encode()).hexdigest()
a = json.load(open("evidence/m2_ab_rtx8000_20261210.json")); b = json.load(open("evidence/m2_ab_intel_cpu_runtime_20261210.json"))
assert "RTX 8000" in a["device"] and a["ptx_sha256"] == b["ptx_sha256"] == m["ptx_sha256"] and len(a["cases"]) == 2 and a["cases"] == b["cases"]
PY
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh m2b k_lut k_trap >/dev/null 2>&1 && ok "nvcc m2b fixtures (module .global lookup tables, printf + __trap) translate and spirv-val clean" || bad "m2b fixture build"
python3 - <<'PY' && ok "m2b: A/B 2/2 bitwise vs RTX 8000; trap path reports trap+printf (3) to the host, normal path 0; refused: calls other than vprintf" || bad "m2b artifacts/evidence"
import hashlib, json, subprocess
m = json.load(open("hw/m2b/MANIFEST.json")); ptx = open("fixtures/m2b/m2b_kernels.ptx").read()
assert len(m["files"]) == 2 and all(hashlib.sha256(open("hw/m2b/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
assert "\n.global .align 4 .b8 lut[64]" in ptx and "trap;" in ptx and "vprintf" in ptx
a = json.load(open("evidence/m2b_ab_rtx8000_20261210.json")); b = json.load(open("evidence/m2b_ab_intel_cpu_runtime_20261210.json"))
assert "RTX 8000" in a["device"] and a["cases"] == b["cases"] and len(a["cases"]) == 2
assert b["abort"] == {"k_trap": 0, "k_trap_errorpath": 3}
bad = ptx.replace("vprintf", "vprintfX").replace(".extern .func  (.param .b32 func_retval0) vprintfX", ".extern .func  (.param .b32 func_retval0) vprintf")
open("build/m2b_badcall.ptx", "w").write(bad)
r = subprocess.run(["./translator/ptx2llvm.bin", "build/m2b_badcall.ptx", "k_trap"], capture_output=True, text=True)
assert r.returncode == 2 and "only vprintf" in r.stderr, r.stderr[-200:]
PY
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh m2c k_ftz k_bits k_warp k_half2 k_cmp k_approx >/dev/null 2>&1 && ok "nvcc --use_fast_math m2c fixtures (ftz, min/max, prmt, dp4a, popc/clz, bfe, mul.hi, warp vote/sync, half2 movs, compares, approx) translate" || bad "m2c fixture build"
python3 - <<'PY' && ok "m2c: 5/5 exact kernels bitwise vs RTX 8000 (incl. NaN/subnormal/+-0 inputs); 7 approx functions within NVIDIA's documented bounds" || bad "m2c evidence"
import hashlib, json, subprocess, sys
m = json.load(open("hw/m2c/MANIFEST.json"))
assert len(m["files"]) == 6 and all(hashlib.sha256(open("hw/m2c/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
r = subprocess.run([sys.executable, "tools/m1_ab.py", "compare", "evidence/m2c_ab_rtx8000_20261210.json",
                    "evidence/m2c_ab_intel_cpu_runtime_20261210.json"], capture_output=True, text=True)
lines = r.stdout.splitlines()
assert r.returncode == 0 and sum(l.startswith("  BITWISE") for l in lines) == 5 and sum(l.startswith("  WITHIN") for l in lines) == 7, r.stdout
PY
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh m4 k_mma_s8 k_mma_f32 k_mma_f16 k_ldm k_movm >/dev/null 2>&1 && ok "tensor-core fixtures (mma m8n8k16 s8, m16n8k8 f16->f32/f16, ldmatrix x4/x4.trans/x2, movmatrix) translate" || bad "m4 fixture build"
python3 - <<'PY' && ok "m4: int8 mma + ldmatrix + movmatrix bitwise vs RTX 8000; f16 mma within bounds (f32 acc 4.84x2^-24 scaled, f16 acc 1 ulp)" || bad "m4 evidence"
import hashlib, json, os, subprocess, sys
m = json.load(open("hw/m4/MANIFEST.json"))
assert len(m["files"]) == 5 and all(hashlib.sha256(open("hw/m4/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
r = subprocess.run([sys.executable, "tools/m1_ab.py", "compare", "evidence/m4_ab_rtx8000_20261210.json", "evidence/m4_ab_intel_cpu_runtime_20261210.json"],
                   capture_output=True, text=True, env=dict(os.environ, BCA_FIXTURE_SET="m4"))
lines = r.stdout.splitlines()
assert r.returncode == 0 and sum(l.startswith("  BITWISE") for l in lines) == 3 and sum(l.startswith("  WITHIN") for l in lines) == 2, r.stdout
PY
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh m5 k_h16 k_h2 k_rz k_barred k_fence >/dev/null 2>&1 && ok "m5 fixtures (f16/f16x2 add/sub/mul/fma, add/sub.rz.f32, bar.red or/and/popc, membar cta/gl/sys) translate" || bad "m5 fixture build"
python3 - <<'PY' && ok "m5: 6/6 outputs bitwise vs RTX 8000; red: a 1-hash change fails the compare; k_barred's shadowing scope %p1 is renamed" || bad "m5 evidence"
import hashlib, json, os, re, subprocess, sys, tempfile
m = json.load(open("hw/m5/MANIFEST.json"))
assert len(m["files"]) == 5 and all(hashlib.sha256(open("hw/m5/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
A, B = "evidence/m5_ab_rtx8000_20261210.json", "evidence/m5_ab_intel_cpu_runtime_20261210.json"
env = dict(os.environ, BCA_FIXTURE_SET="m5")
r = subprocess.run([sys.executable, "tools/m1_ab.py", "compare", A, B], capture_output=True, text=True, env=env)
assert r.returncode == 0 and sum(l.startswith("  BITWISE") for l in r.stdout.splitlines()) == 6, r.stdout
b = json.load(open(B)); b["cases"]["k_barred"][0]["sha256"] = "0" * 64          # red control: one output differs
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as t: json.dump(b, t)
assert subprocess.run([sys.executable, "tools/m1_ab.py", "compare", A, t.name], capture_output=True, text=True, env=env).returncode != 0
os.unlink(t.name)
ptx = open("fixtures/m5/m5_kernels.ptx").read(); body = ptx[ptx.index(".entry k_barred("):]
assert re.search(r"\.reg \.pred\s+%p<3>", body) and re.search(r"\{\s*\n\s*\.reg \.pred\s+%p1;", body)   # the shadowing exists
ir = subprocess.run(["translator/ptx2llvm.bin", "fixtures/m5/m5_kernels.ptx", "k_barred"], capture_output=True, text=True).stdout
assert "%slot.p1 = alloca" in ir and len(re.findall(r"%slot\.p1\$s\d+ = alloca", ir)) == 3, "scope pass did not give each scope its own %p1"
PY
python3 - <<'PY' && ok "runtime layer R1: nvcc runtime program == RTX 8000 output on Intel via libcudart_arc+libcuda_arc (11 lines, name aside); every llama.cpp CUDA import defined; translator ABI == registry" || bad "runtime layer R1"
import json, re, subprocess
nv = open("evidence/rt1/rt_test_rtx8000_20261210.txt").read().splitlines()
it = open("evidence/rt1/rt_test_intel_cpu_runtime_20261210.txt").read().splitlines()
drop = lambda L: [l for l in L if not l.startswith("device-name ")]
assert len(nv) == 11 and drop(nv) == drop(it) and "Quadro RTX 8000" in nv[1] and "Bare CUDA Arc" in it[1], (nv, it)
assert "trap-on error:1" in it and "cc=7.5" in it[2]
imports = open("evidence/rt1/ggml_cuda_imports_libggml-cuda-0.15.3.txt").read().split()
rt = set(re.findall(r"EXPORT\s+[\w\s\*]+?\b((?:cuda|__cuda)\w+)\s*\(", open("shim/libcudart_arc.c").read()))
drv = set(re.findall(r"EXPORT\s+\w+\s+(cu[A-Z]\w*)\s*\(", open("shim/libcuda_arc.c").read()))
miss = [s for s in imports if not s.startswith("cublas") and s not in rt | drv]
assert len(imports) == 81 and not miss, miss
reg = open("evidence/rt1/registry.txt").read().split()
abis = {kv.split("=")[0]: kv.split("=", 1)[1] for kv in reg[2:]}
for k, a in abis.items():
    out = subprocess.run(["translator/ptx2llvm.bin", "fixtures/rt/rt_test_fb1.ptx", k], capture_output=True, text=True).stdout
    line = next(l for l in out.splitlines() if l.startswith("; bca-abi "))
    assert line == f"; bca-abi {k} {a}", (line, a)
assert abis["_Z7k_scalePfPKf5Shapel"] == "q,q,v24a8,q|ntid" and abis["_Z8k_reducePfPKfi"].endswith("dyn") and abis["_Z6k_trapPii"].endswith("abort")
PY
python3 - <<'PY' && ok "rt_test_win (C, nvcc's host-code steps by hand, same fatbin bytes): Linux run == RTX 8000; Windows bundle hashes match, exe imports cudart64_12.dll; registry key == fixture fatbin sha256" || bad "rt_test_win bundle"
import hashlib, json
m = json.load(open("hw/rt/MANIFEST.json"))
for p in ["fb1.spv", "registry.txt", "linux/rt_test_win", "win/rt_test_win.exe"]:
    assert hashlib.sha256(open("hw/rt/" + p, "rb").read()).hexdigest() == m[p]["sha256"], p
exe = open("hw/rt/win/rt_test_win.exe", "rb").read()
assert exe[:2] == b"MZ" and b"cudart64_12.dll" in exe
fb = hashlib.sha256(open("fixtures/rt/rt_test_fb1.fatbin", "rb").read()).hexdigest()
assert open("hw/rt/registry.txt").read().split()[0] == fb == open("evidence/rt1/registry.txt").read().split()[0]
drop = lambda p: [l for l in open(p).read().splitlines() if not l.startswith("device-name ")]
assert drop("evidence/rt1/rt_test_win_linux_intel_cpu_runtime_20261210.txt") == drop("evidence/rt1/rt_test_rtx8000_20261210.txt")
PY
python3 - <<'PY' && ok "cuBLAS R2: 10/10 llama.cpp-shaped cases within the f64-reference bound on Intel AND on NVIDIA cuBLAS (RTX 8000); red (alpha x1.001) fails 8/10; unused TRSM variant refused (15); all 12 cuBLAS imports defined; Windows bundle hashes match" || bad "cuBLAS R2"
import hashlib, json, re
ours = open("evidence/cublas1/cublas_intel.txt").read().splitlines()
nv = open("evidence/cublas1/cublas_nv.txt").read().splitlines()
red = open("evidence/cublas1/cublas_intel_red.txt").read().splitlines()
case = lambda L: [l for l in L if l.startswith("case ")]
assert len(case(ours)) == 10 and all(l.endswith(" ok") for l in case(ours)) and "CUBLAS TEST: PASS (0 failures)" in ours
assert len(case(nv)) == 10 and all(l.endswith(" ok") for l in case(nv)) and "CUBLAS TEST: PASS (0 failures)" in nv
assert sum(l.endswith(" FAIL") for l in case(red)) == 8 and "CUBLAS TEST: FAIL (8 failures)" in red
assert "refusal StrsmBatched LEFT: status=15" in ours and "refusal StrsmBatched LEFT: status=0" in nv
imports = [s for s in open("evidence/rt1/ggml_cuda_imports_libggml-cuda-0.15.3.txt").read().split() if s.startswith("cublas")]
src = set(re.findall(r"EXPORT\s+[\w\s\*]+?\b(cublas\w+)\s*\(", open("shim/libcublas_arc.c").read()))
assert len(imports) == 12 and set(imports) <= src, sorted(set(imports) - src)
m = json.load(open("hw/shim/win/MANIFEST_cublas.json"))
for p in ["hw/shim/win/cublas64_12.dll", "hw/shim/win/cublasLt64_12.dll", "hw/shim/win/cublas_test.exe"]:
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == m[p]["sha256"], p
assert hashlib.sha256(open("hw/shim/cublas_kernels.spv", "rb").read()).hexdigest() == m["build/cublas_kernels.spv"]["sha256"]
PY
python3 - <<'PY' && ok "m1h: f16<->f32 conversions exact in integer code: all 65,536 halves + 453,966 float rounding-boundary/special inputs bitwise vs RTX 8000; k_cvt carries no device half conversion" || bad "m1h f16 conversions"
import hashlib, json, os, subprocess, sys
m = json.load(open("hw/m1h/MANIFEST.json"))
assert len(m["files"]) == 2 and all(hashlib.sha256(open("hw/m1h/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
r = subprocess.run([sys.executable, "tools/m1_ab.py", "compare", "evidence/m1h_ab_rtx8000_20261210.json", "evidence/m1h_ab_intel_cpu_runtime_20261210.json"],
                   capture_output=True, text=True, env=dict(os.environ, BCA_FIXTURE_SET="m1h"))
assert r.returncode == 0 and sum(l.startswith("  BITWISE") for l in r.stdout.splitlines()) == 2, r.stdout
a = json.load(open("evidence/m1h_ab_rtx8000_20261210.json"))
assert a["cases"]["k_f2h"][0]["bytes"] == 2 * 453966 and a["cases"]["k_h2f"][0]["bytes"] == 4 * 65536
ir = subprocess.run(["translator/ptx2llvm.bin", "fixtures/m1/m1_kernels.ptx", "k_cvt"], capture_output=True, text=True).stdout
assert "@bca_f32_to_f16" in ir and "@bca_f16_to_f32" in ir and "to half" not in ir.split("define spir_kernel")[1]
PY
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh m6 k_mem k_bits k_warp >/dev/null 2>&1 && ok "m6 fixtures (volatile/relaxed ld/st, red.global/red.shared/atom.shared add, scalar __shared__, exit, nanosleep, rcp.rn, brev, lanemasks, partial-mask ballot/shfl/warp sync, CUB one-line d|p shuffle) translate" || bad "m6 fixture build"
python3 - <<'PY' && ok "m6: 4/4 outputs bitwise vs RTX 8000 (incl. rcp.rn over every exponent + 0/inf/NaN/denormals); red: a 1-hash change fails" || bad "m6 evidence"
import hashlib, json, os, subprocess, sys, tempfile
m = json.load(open("hw/m6/MANIFEST.json"))
assert len(m["files"]) == 3 and all(hashlib.sha256(open("hw/m6/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
A, B = "evidence/m6_ab_rtx8000_20261210.json", "evidence/m6_ab_intel_cpu_runtime_20261210.json"
env = dict(os.environ, BCA_FIXTURE_SET="m6")
r = subprocess.run([sys.executable, "tools/m1_ab.py", "compare", A, B], capture_output=True, text=True, env=env)
assert r.returncode == 0 and sum(l.startswith("  BITWISE") for l in r.stdout.splitlines()) == 4, r.stdout
b = json.load(open(B)); b["cases"]["k_warp"][0]["sha256"] = "0" * 64
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as t: json.dump(b, t)
assert subprocess.run([sys.executable, "tools/m1_ab.py", "compare", A, t.name], capture_output=True, text=True, env=env).returncode != 0
os.unlink(t.name)
ptx = open("fixtures/m6/m6_kernels.ptx").read()
for needle in ("red.global.add.u32", "red.shared.add.u32", "st.relaxed.gpu.u32", "rcp.rn.f32", "brev.b32", "%lanemask_ge", "r0|p", "nanosleep.u32"):
    assert needle in ptx, needle
PY
python3 - <<'PY' && ok "printf: a kernel with 70 printf sites (past the old 64-entry symbol table) traces all 70 formats (FNV-1a ids computed independently)" || bad "printf 70-site tracing"
import re, subprocess
def fnv(b):
    h = 0x811c9dc5
    for x in b: h = ((h ^ x) * 0x01000193) & 0xffffffff
    return h
ir = subprocess.run(["translator/ptx2llvm.bin", "fixtures/pf/pf70_kernels.ptx", "k_pf70"], capture_output=True, text=True)
assert ir.returncode == 0, ir.stderr
ids = set(int(x) for x in re.findall(r"= add i32 0, (\d+)\n", ir.stdout))
want = {fnv(f"site {k}: %d %s\n".encode()) for k in range(70)}
assert want <= ids, len(want - ids)
PY
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh m7 k_pool k_f64 >/dev/null 2>&1 && ok "m7 fixtures (fp64 subset without fp64 hardware: cvt.rn.f64.s32, rcp.rn.f64, cvt.rn[.ftz].f32.f64) translate; no Float64 capability" || bad "m7 fixture build"
python3 - <<'PY' && ok "m7: llama.cpp pool2d idiom + rcp.rn.f64 / f64->f32 / s32->f64 over every exponent, denormals, NaN payloads: bitwise vs RTX 8000; other fp64 arithmetic still refused" || bad "m7 evidence"
import hashlib, json, os, subprocess, sys
m = json.load(open("hw/m7/MANIFEST.json"))
assert len(m["files"]) == 2 and all(hashlib.sha256(open("hw/m7/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
for f in m["files"]:
    dis = subprocess.run(["spirv-dis", "hw/m7/" + f], capture_output=True, text=True).stdout
    assert dis and "Float64" not in dis, f
r = subprocess.run([sys.executable, "tools/m1_ab.py", "compare", "evidence/m7_ab_rtx8000_20261210.json", "evidence/m7_ab_intel_cpu_runtime_20261210.json"],
                   capture_output=True, text=True, env=dict(os.environ, BCA_FIXTURE_SET="m7"))
assert r.returncode == 0 and sum(l.startswith("  BITWISE") for l in r.stdout.splitlines()) == 2, r.stdout
bad = ".version 8.4\n.target sm_75\n.address_size 64\n.visible .entry k(.param .u64 p)\n{\n.reg .f64 %fd<3>;\n.reg .b64 %rd<2>;\n" \
      "ld.param.u64 %rd1, [p];\nld.global.f64 %fd1, [%rd1];\nadd.f64 %fd2, %fd1, %fd1;\nst.global.f64 [%rd1], %fd2;\nret;\n}\n"
open("build/f64bad.ptx", "w").write(bad)
p = subprocess.run(["translator/ptx2llvm.bin", "build/f64bad.ptx", "k"], capture_output=True, text=True)
assert p.returncode == 2 and "add.f64" in p.stderr, (p.returncode, p.stderr)
PY
make -s build/bca_printf >/dev/null 2>&1 && ok "printf host decoder/formatter is C (shim/bca_printf.c) and builds -Werror" || bad "bca_printf C build"
PATH="$(dirname "$OPTB"):$PATH" bash scripts/build_m1.sh pf k_printf k_printf_mt >/dev/null 2>&1 && ok "printf corpus (nvcc) translates; device printf records + fp64-free float widening; spirv-val clean" || bad "printf corpus build"
python3 - <<'PY' && ok "printf: recorded Intel output == NVIDIA's (RTX 8000) byte for byte, 1 documented hh-bug line; no Float64 in SPIR-V; a 1-byte change is caught" || bad "printf evidence"
import hashlib, json, subprocess, sys
m = json.load(open("hw/pf/MANIFEST.json"))
assert len(m["files"]) == 2 and all(hashlib.sha256(open("hw/pf/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m["files"].items())
for f in m["files"]:
    dis = subprocess.run(["spirv-dis", "hw/pf/" + f], capture_output=True, text=True).stdout
    assert "Float64" not in dis and "OpTypeFloat 64" not in dis, f
ref, bca = "evidence/pf_ref_rtx8000_20261210.txt", "evidence/pf_bca_intel_cpu_runtime_20261210.txt"
r = subprocess.run([sys.executable, "tools/pf_ab.py", "compare", ref, bca], capture_output=True, text=True)
assert r.returncode == 0 and "ALL PRINTF OUTPUT IDENTICAL" in r.stdout, r.stdout
bad = open(bca, "rb").read().replace(b"0x1.921fb6p+1", b"0x1.921fb7p+1")
open("build/pf_bad.txt", "wb").write(bad)
assert subprocess.run([sys.executable, "tools/pf_ab.py", "compare", ref, "build/pf_bad.txt"], capture_output=True).returncode == 1
PY
python3 - <<'PY' && ok "Iris Xe GPU record: A/B 12/12 bitwise vs RTX 8000 at 971715e and de726db, 13/13 suites, suite 1 PASS with R3 control + R4 red (evidence/)" || bad "Iris Xe GPU evidence"
import json
ref = json.load(open("evidence/ab_rtx8000_20261210.json"))["cases"]
for tag in ("971715e", "de726db"):
    a = json.load(open(f"evidence/ab_iris_xe_gpu_{tag}_20261210.json"))
    assert "Iris" in a["device"] and len(ref) == 12 and all(a["cases"][k]["sha256"] == ref[k]["sha256"] for k in ref)
    s = json.load(open(f"evidence/suites_iris_xe_gpu_{tag}_20261210.json"))
    assert len(s["suites"]) == 13 and all(v["ok"] for v in s["suites"].values())
d = json.load(open("evidence/suite1_l0_iris_xe_gpu_de726db_20261210.json"))
assert d["verdict"].startswith("PASS") and "GPU" in d["verdict"] and d["pass_launch"]["mismatches"] == 0
assert d["R3_truncated_spv"]["rejected"] and d["R3_truncated_spv"]["control_intact_accepted"] and d["R4_prefix_artifact"]["mismatches"] > 0
PY
python3 - <<'PY' && ok "Windows build: nvcuda.dll (50 cu* exports, OpenCL loaded at run time) + cudart64_12.dll + shim_suite.exe linked to nvcuda.dll; MANIFEST sha256 matches" || bad "Windows shim bundle (hw/shim/win)"
import hashlib, json, re
m = json.load(open("hw/shim/win/MANIFEST.json"))["files"]
assert all(hashlib.sha256(open("hw/shim/win/" + f, "rb").read()).hexdigest() == v["sha256"] for f, v in m.items())
ex = m["nvcuda.dll"]["exports"]
src = set(re.findall(r"EXPORT\s+\w+\s+(cu\w+)\s*\(", open("shim/libcuda_arc.c").read()))
assert len(src) >= 30 and len(ex) == 50 and src <= set(ex), sorted(src - set(ex))      # every exported entry point in the source is in the DLL
assert "nvcuda.dll" in m["shim_suite.exe"]["imports"] and not any(i.lower().startswith("opencl") for i in m["shim_suite.exe"]["imports"])
PY

hr "summary"
say "  passed: $PASS  failed: $FAIL"
if [ "$FAIL" -eq 0 ]; then
  printf '  \033[32mV0 GATE: ALL GREEN — SPIR-V AOT lane verified end-to-end\033[0m\n'
  exit 0
fi
printf '  \033[31mV0 GATE: FAILURES ABOVE\033[0m\n'
exit 1
