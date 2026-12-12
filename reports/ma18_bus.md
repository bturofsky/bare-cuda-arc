Part B (MODEL_ADAPTATION-18) COMPLETE — bare-cuda-arc's first live execution on Intel hardware.

WHAT: vectorAdd.spv (the PTX->LLVM->SPIR-V translated artifact) executed on the laptop's Iris Xe via Level Zero; element-verified: 0 mismatches, N=1000 (non-multiple of WG=64). Red controls shown red: corrupted output -> exactly 1 mismatch; wrong _ntid_x -> 455 visible mismatches; invalid .spv -> driver rejects at module create ("InvalidModule: invalid magic number"). verify_arc.sh live gate: "SUITE 1 GATE: GREEN".

EVIDENCE: row comment on MODEL_ADAPTATION-18 (full report) + VERIFIED.md dated section in the repo. Commits: laptop clone main @670a3c5 (targets/iris-xe.mk, 64-bit builtin fix + %tid.x->get_local_id correctness fix in translator, host/suite1_l0_win.c, verify_arc live gate, 32/32 harness green on Linux lane).

SO WHAT: ROADMAP phase 2 suite 1 is GREEN on Intel hardware. Honest scope unchanged: one vectorAdd-class kernel via Level Zero; not Qwen4; barriers/shuffles/atomics remain later milestones.

NEXT: Ben — push main @670a3c5 to github.com/bturofsky/bare-cuda-arc (bturofsky push credentials not available on laptop/bb23/mac-mini; bundles at bb23:/tmp/arc-final5.bundle). Row ownership should move to the bare-cuda-arc session. Suites 2-4 (Xe census, zero-copy, L0 multi-device) are next. No listeners, no weights.

REF: MODEL_ADAPTATION-18 (row comment = full report), VERIFIED.md 2026-12-10 section.
