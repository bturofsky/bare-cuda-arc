#!/usr/bin/env bash
# verify_arc.sh — the hardware gate (phase 2 of the roadmap).
#
# Detects a live Arc host (intel-compute-runtime + Level Zero / OpenCL) and
# runs the on-GPU acceptance suites — the analog of the family's A/B gates.
# When no Intel GPU is present it says so honestly and exits 0 — the AOT
# lane above is verified hardware-free; nothing here is faked.
set -uo pipefail

# ---- Windows host: the L0 loader ships with the graphics driver ----------
if [ -n "${windir:-}" ] || [ -n "${WinDir:-}" ] || [ "${OS:-}" = "Windows_NT" ] || uname -s 2>/dev/null | grep -qi windows; then
  EXE=""
  for cand in build/iris-xe/suite1_l0_win.exe ./suite1_l0_win.exe; do
    [ -f "$cand" ] && EXE="$cand" && break
  done
  SPV=""
  for cand in build/iris-xe/vectorAdd.spv ./vectorAdd.spv; do
    [ -f "$cand" ] && SPV="$cand" && break
  done
  if [ -n "$EXE" ] && [ -n "$SPV" ]; then
    echo "  Level Zero host detected — running suite 1 (positive + 4 red controls)"
    rc_total=0

    out=$("$EXE" "$SPV" 2>&1) || rc_total=1
    echo "$out" | grep -E '^{'
    echo "$out" | grep -q "SUITE1 PASS" && echo "  positive: PASS" || { echo "  positive: FAIL"; rc_total=1; }

    out=$("$EXE" "$SPV" --red-corrupt 2>&1)
    echo "$out" | grep -E '^{'
    echo "$out" | grep -q "RED-1 DETECTED" && echo "  red-1 (corrupted output -> exactly 1 mismatch): DETECTED" || { echo "  red-1: NOT DETECTED"; rc_total=1; }

    out=$("$EXE" "$SPV" --red-wrong-ntid 2>&1)
    echo "$out" | grep -E '^{'
    echo "$out" | grep -q "RED-2 DETECTED" && echo "  red-2 (wrong _ntid_x -> visible mismatches): DETECTED" || { echo "  red-2: NOT DETECTED"; rc_total=1; }

    errfile=$(mktemp)
    "$EXE" "$SPV" --red-badspv 2>"$errfile"
    if grep -q "InvalidModule" "$errfile"; then
      echo "  red-3 (invalid .spv -> driver rejects at module create): DETECTED"
      grep -m1 "InvalidModule" "$errfile" | sed 's/^/    /'
    else
      echo "  red-3: NOT DETECTED"; rc_total=1
    fi
    rm -f "$errfile"

    # red-4: the committed pre-fix artifact (tid.x lowered to the GLOBAL id, the bug fixed in bd48e88) must produce
    # wrong answers on the device; if it passes, the multi-group launch is not exercising the threadIdx lowering.
    PRE=hw/iris-xe/vectorAdd_prefix.spv
    if [ -f "$PRE" ]; then
      out=$("$EXE" "$PRE" 2>&1)
      echo "$out" | grep -E '^{'
      if echo "$out" | grep -qE "SUITE1 FAIL: [1-9][0-9]* mismatches"; then
        echo "  red-4 (pre-fix tid.x -> global id artifact -> wrong answers on hardware): DETECTED"
      else
        echo "  red-4: NOT DETECTED (pre-fix artifact passed or did not run)"; rc_total=1
      fi
    else
      echo "  red-4: $PRE missing"; rc_total=1
    fi

    if [ "$rc_total" -eq 0 ]; then
      echo "  SUITE 1 GATE: GREEN — first live execution on Intel hardware verified"
    else
      echo "  SUITE 1 GATE: FAILURES ABOVE"
    fi
    exit "$rc_total"
  fi
fi

CLINFO=""
for c in clinfo /opt/rocm/bin/clinfo; do command -v "$c" >/dev/null 2>&1 && CLINFO="$c" && break; done

echo "Bare CUDA Arc — hardware gate"
if [ -z "$CLINFO" ]; then
  echo "  no OpenCL host probe detected (clinfo absent)"
  echo "  status: HARDWARE GATE PENDING — v0 is verified through the validated"
  echo "          SPIR-V level (see VERIFIED.md); live-GPU suites arm automatically"
  echo "          on the Arc host (intel-compute-runtime + clinfo, then Level Zero)."
  exit 0
fi

GPU=$("$CLINFO" 2>/dev/null | grep -m1 "Device Name" || echo unknown)
echo "  OpenCL host detected — GPU: $GPU"
if echo "$GPU" | grep -qi "intel" && command -v python3 >/dev/null 2>&1; then
  echo "  running suite 1 (tools/cl_host.py) on the live Intel device"
  python3 tools/cl_host.py run --spv hw/iris-xe/vectorAdd.spv --prefix-spv hw/iris-xe/vectorAdd_prefix.spv --out build/hw-gate
  exit $?
fi
echo "  planned suites (ROADMAP phase 2):"
echo "    1. host-load: clCreateProgramWithIL of build/arc-a770/vectorAdd.spv +"
echo "       clSetKernelArg + launch, element-verified vs CPU truth"
echo "    2. Xe core census: grid-stride + local-memory reduction across EUs"
echo "    3. zero-copy: CL_MEM_ALLOC_HOST_PTR path vs device copy"
echo "    4. Level Zero multi-device lane (Flex 170 class)
    provenance receipts (A1 contract): every launch writes one JSON line —
      {device, kernel, grid, block, gpu_start, gpu_end, status, artifact}
      — validated by the suite before any result claim is recorded."
echo "  implementation lands with the host (ROADMAP.md phase 2) — nothing to fake here."
exit 0
