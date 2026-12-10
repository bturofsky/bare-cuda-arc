#!/usr/bin/env bash
# Windows build of libcuda_arc: nvcuda.dll (the file name every Windows CUDA program loads) + shim_suite.exe (the
# unmodified driver-API test program, linked against nvcuda.dll exactly as a real Windows CUDA program is), both
# MinGW-w64 cross-compiled on the Linux host so the Windows machine needs no compiler. Writes
# hw/shim/win/MANIFEST.json (sha256, bytes, provenance, exports). Run on the Linux host (bb23).
#   CUDA_INC: directory holding NVIDIA's cuda.h (headers only; nothing NVIDIA is linked or shipped)
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_INC=${CUDA_INC:-/usr/local/cuda-13.0.1/include}
W=hw/shim/win
make -s shim-win
x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -Werror -I"$CUDA_INC" test/shim_suite.c -o "$W/shim_suite.exe" -L"$W" -lnvcuda -static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
rm -f "$W/libnvcuda.a"                                    # import lib: build by-product, not shipped
exports=$(x86_64-w64-mingw32-objdump -p "$W/nvcuda.dll" | sed -n '/\[Ordinal\/Name Pointer\] Table/,/^$/p' | grep -oE 'cu[A-Za-z0-9_]+' | sort)
imports=$(x86_64-w64-mingw32-objdump -p "$W/shim_suite.exe" | awk '/DLL Name/{print $3}' | sort | tr '\n' ' ')
python3 - "$W" "$exports" "$imports" "$(x86_64-w64-mingw32-gcc --version | head -1)" <<'PY'
import hashlib, json, os, sys
d, exports, imports, cc = sys.argv[1], sys.argv[2].split(), sys.argv[3].split(), sys.argv[4]
f = lambda n: {"bytes": os.path.getsize(os.path.join(d, n)),
               "sha256": hashlib.sha256(open(os.path.join(d, n), "rb").read()).hexdigest()}
m = {"compiler": cc,
     "files": {"nvcuda.dll": dict(f("nvcuda.dll"), provenance="shim/libcuda_arc.c + backend_opencl.c + backend_l0.c, OpenCL.dll / ze_loader.dll loaded at run time",
                                  exports=exports),
               "cudart64_12.dll": dict(f("cudart64_12.dll"), provenance="shim/libcudart_arc.c (our CUDA runtime API), imports nvcuda.dll"),
               "shim_suite.exe": dict(f("shim_suite.exe"), provenance="test/shim_suite.c against NVIDIA cuda.h, linked to nvcuda.dll",
                                      imports=imports)}}
json.dump(m, open(os.path.join(d, "MANIFEST.json"), "w"), indent=1)
print(len(exports), "exports;", "imports:", " ".join(imports))
PY
