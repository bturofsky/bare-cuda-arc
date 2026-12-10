# Handoff — Iris Xe GPU gate for milestones 1-5 (laptop seat)

STATE: bare-cuda-arc origin/main (pull first; runtime layer R1 landed after 83498a9). Milestones 1, 2, 2b, printf, 2c, 4 and 5 are bitwise-identical to
the Quadro RTX 8000 on Intel's OpenCL CPU runtime only. None has run on the Iris Xe GPU (VERIFIED.md "GATE STATUS").
The last GPU proof is section 17 (971715e / de726db). The goal is CUDA on the GPU, so these are the open gate.

NEXT (on the laptop, Iris Xe, OpenCL GPU device; no bb23 time needed: the RTX 8000 records are committed):
1. `git pull` to 83498a9 or later; use the committed `hw/<set>/*.spv` as they are (do NOT rebuild them: the
   records were checked against these exact bytes; `hw/<set>/MANIFEST.json` holds their sha256).
2. For each SET in m1 m2 m2b m2c m4 m5:
   `set BCA_FIXTURE_SET=<SET>` then
   `python tools/m1_ab.py run --backend opencl --device gpu --out evidence/<SET>_ab_irisxe_gpu_20261210.json`
   `python tools/m1_ab.py compare evidence/<SET>_ab_rtx8000_20261210.json evidence/<SET>_ab_irisxe_gpu_20261210.json`
   Pass = exit 0. Expected verdict lines: m1 7 BITWISE, m2 2, m2b 2 BITWISE plus the trap launch reporting abort flag 3 (trap + printf), m2c 5 BITWISE + 7 WITHIN
   (approx math, bounded), m4 3 BITWISE + 2 WITHIN, m5 6 BITWISE.
3. printf: `python tools/pf_ab.py run --backend opencl --device gpu --out evidence/pf_bca_irisxe_gpu_20261210.txt`
   then `python tools/pf_ab.py compare evidence/pf_ref_rtx8000_20261210.txt evidence/pf_bca_irisxe_gpu_20261210.txt`
   (pass = byte-exact except the one documented %hh line).
3b. Driver API (the Windows DLL was rebuilt in 430fa16, so the section-17 GPU pass no longer covers it):
   `hw\shim\win\run_shim_suite.cmd gpu` -> must print `SHIM SUITE: PASS` and the same five hashes as VERIFIED section 12.
3c. Runtime layer R1 (our cudart64_12.dll + nvcuda.dll): `hw\rt\win\run_rt_test_win.cmd gpu` -> must print
   `RT_TEST_WIN: PASS` (10 lines identical to evidence\rt1\rt_test_rtx8000_20261210.txt, device name aside, incl. the
   trap reported as an error). Also report whether any `libcuda_arc: arg N (q8) rejected` line appears: 64-bit scalars
   ride clSetKernelArgSVMPointer with a non-address value; Intel's CPU runtime accepts that, the GPU driver is unverified.
3d. cuBLAS R2 (our cublas64_12.dll): `hw\shim\win\run_cublas_test.cmd gpu` -> must print `CUBLAS TEST: PASS (0 failures)` and
   `refusal StrsmBatched LEFT: status=15`; then `run_cublas_test.cmd gpu --red` must report 8 failures. Report every
   `e=` value (they are compared with evidence/cublas1/cublas_nv.txt).
3e. LEVEL ZERO (landed after the steps above were written): the DLLs now default to Level Zero on the GPU. Run 3b, 3c and
   3d TWICE: first as-is (Level Zero), then with `set CUDA_ARC_BACKEND=opencl` (OpenCL GPU), and report both. Copy every
   stderr line starting `libcuda_arc:` — especially "SPIR-V fallback" lines (the precompiled tgllp binary was rejected)
   and any zeInit / zeModuleCreate / zeKernel* error code. A crash or hang is a result: note the last line printed.
3f. f16 conversion fix (section 30): re-run step 2 for SET m1 and the new SET m1h (`evidence/m1h_ab_rtx8000_20261210.json`)
   on the GPU, under both backends (default Level Zero, then `CUDA_ARC_BACKEND=opencl` for the m1_ab tool's own OpenCL
   path: the tool always uses OpenCL — run it as-is). Pass = m1 7 BITWISE, m1h 2 BITWISE. The MinGW runtime DLLs are no
   longer needed (statically linked); delete your copies before 3b-3e so the bundle is tested as shipped.
4. Red control, once: corrupt one byte of any one output in a GPU record and re-run compare; it must FAIL.
5. Report ONE five-field bus message to lane:model_adaptation-lane: per set the compare exit code and the
   BITWISE/WITHIN/DIFFER counts, the GPU device string, the driver version, and the paths of the records. Commit the
   records (stage by name) or send them; do not summarise a DIFFER away: the first differing element index is
   the useful evidence.

If a kernel fails to BUILD on the GPU (e.g. "sub-group size 32 not supported"), record the exact build log. Every
warp-using kernel requires SubgroupSize 32 in its SPIR-V, so a width problem shows up as a build error, not wrong data.

LIVE: nothing running for this; no bb23 claim needed.
CANONICAL: bare-cuda-arc VERIFIED.md sections 18-26 + GATE STATUS; tools/m1_ab.py; tools/pf_ab.py; evidence/*_rtx8000_*.
