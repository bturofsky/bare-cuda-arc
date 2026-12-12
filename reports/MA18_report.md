# MODEL_ADAPTATION-18 Part B — COMPLETE (Iris Xe first execution)

WHAT: bare-cuda-arc's first live execution on Intel hardware achieved on the laptop's Iris Xe via Level Zero. vectorAdd.spv (the PTX→LLVM→SPIR-V translated artifact) launched through zeModuleCreate/zeKernel and was element-verified: all 1000 elements match CPU truth. Three red controls shown red. Targets/iris-xe registered (SPIR-V env spv1.5 QUERIED via CL_DEVICE_IL_VERSION). Harness grew to 32 checks, ALL GREEN on the Linux AOT lane.

EVIDENCE (all measured 2026-12-10 on LINKBOX laptop + bb23 Linux lane):
- Commits: main @670a3c5 (laptop clone, full chain from e506b27) — mirrored on bb23 branch iris-xe-final5. PUSH TO GITHUB BLOCKED: no machine reachable from here holds bturofsky push credentials (bb23llc token/keys denied on this repo; mac-mini key = bb23llc too) — Ben must push or grant a token; bundles at /tmp/arc-final5.bundle on bb23.
- Suite 1 receipts (Level Zero, ze_loader.dll): positive = 0 mismatches (kernel 0.2-0.5 ms); red-1 corrupted output -> exactly 1 mismatch (checker can fail); red-2 wrong _ntid_x (32) -> 455 visible mismatches; red-3 invalid .spv -> driver rejects at module create, stderr "InvalidModule: invalid magic number" (driver also terminates the process with exit 0 — recorded honestly).
- verify_arc.sh: Windows live gate now RUNS suite 1 (positive + 3 red controls) — "SUITE 1 GATE: GREEN — first live execution on Intel hardware verified", exit 0.
- Toolchain receipts (B7 rule): LLVM 21.1.8 (Ubuntu opt), llvm-spirv-21 21.1.8, SPIRV-Tools v2026.1, mingw-w64 GCC 13-win32, ze_api.h from oneAPI Level Zero (MIT), pyopencl (probe only). Nothing listens on the laptop; no model weights moved.

THREE DRIVER FINDINGS (recorded in VERIFIED.md, worked around in-repo):
1. NEO OpenCL ICD (clCreateProgramWithIL): imported builtin VARIABLES build but read garbage (constant-store probe: writes never land) on driver 32.0.101.7085.
2. Same path rejects TS1 imported builtin FUNCTIONS: clBuildProgram -11 with empty log; L0 zeKernelCreate returns ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED for the TS1 function form.
3. Level Zero path binds imported builtin VARIABLES ONLY as v3ulong (64-bit, spir64-native width). v3uint forms read garbage. Translator now emits 64-bit get_local_id/get_group_id calls + trunc to i32.
PLUS a translator CORRECTNESS bug found BY the milestone: %tid.x (CUDA threadIdx, per-group LOCAL id) was mapped to get_global_id, double-counting the group offset — latent since v0 because nothing had ever executed. Now maps to get_local_id; red-2's 455 mismatches under wrong _ntid_x confirm the semantics empirically.

SO WHAT: ROADMAP phase 2 suite 1 is GREEN on Intel hardware. Honest scope unchanged (B6): one vectorAdd-class kernel via Level Zero; not Qwen4; barriers/shuffles/atomics/matmul remain separate milestones. The OpenCL ICD IL path is unusable for imported builtins on this driver — L0 is the live lane (matches the repo's driver-lane story).

NEXT: (1) Ben: push main @670a3c5 to github.com/bturofsky/bare-cuda-arc (credentials are not available on any machine reachable from the laptop). (2) This row's ownership should move to the bare-cuda-arc session per the handoff. (3) Phase 2 suites 2-4 (Xe census, zero-copy, L0 multi-device) are the next milestones.

REF: MODEL_ADAPTATION-18 AC1-AC5 all met; VERIFIED.md "FIRST EXECUTION ON INTEL HARDWARE — Iris Xe (2026-12-10)"; scripts/verify_arc.sh (live gate); host/suite1_l0_win.c; targets/iris-xe.mk.
