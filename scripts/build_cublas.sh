#!/usr/bin/env bash
# libcublas_arc: shim/cublas_kernels.cl -> SPIR-V (clang, ours) embedded -> libcublas.so.12 (+ empty libcublasLt.so.12,
# which llama.cpp's libggml-cuda lists as needed but imports nothing from) and the Windows DLLs. Run on bb23.
set -euo pipefail
cd "$(dirname "$0")/.."
LLVM_BIN=${LLVM_BIN:-/usr/lib/llvm-21/bin}
SPIRV_MAX=$(awk -F= '/^TARGET_SPIRV_MAX/{gsub(/[ \t]/,"",$2);print $2}' targets/iris-xe.mk)
mkdir -p build hw/shim/lib hw/shim/win
"$LLVM_BIN/clang" -cl-std=CL2.0 -target spir64-unknown-unknown -O2 -emit-llvm -c -Xclang -finclude-default-header \
  shim/cublas_kernels.cl -o build/cublas_kernels.bc
llvm-spirv --spirv-max-version="$SPIRV_MAX" build/cublas_kernels.bc -o build/cublas_kernels.spv
spirv-val --target-env "spv$SPIRV_MAX" build/cublas_kernels.spv
python3 - <<'PY'
b = open("build/cublas_kernels.spv", "rb").read()
open("build/cublas_spv.c", "w").write("/* generated from shim/cublas_kernels.cl */\n#include <stddef.h>\n"
    f"__attribute__((aligned(4))) const unsigned char cublas_spv[{len(b)}] = {{{','.join(map(str, b))}}};\n"
    f"const size_t cublas_spv_len = {len(b)};\n")
PY
printf 'libcublas.so.12 {\n  global: *;\n};\n' > build/libcublas_arc.map
make -s cudart
gcc -O2 -Wall -Wextra -Werror -shared -fPIC -fvisibility=hidden -Wl,-soname,libcublas.so.12 -Wl,--version-script=build/libcublas_arc.map \
  -o hw/shim/lib/libcublas.so.12 shim/libcublas_arc.c build/cublas_spv.c -Lhw/shim/lib -l:libcudart.so.12 -l:libcuda.so.1 -ldl
echo 'void bca_cublaslt_placeholder(void) {}' > build/cublaslt_stub.c
gcc -O2 -shared -fPIC -Wl,-soname,libcublasLt.so.12 -o hw/shim/lib/libcublasLt.so.12 build/cublaslt_stub.c
make -s shim-win
x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -Werror -shared -o hw/shim/win/cublas64_12.dll shim/libcublas_arc.c build/cublas_spv.c \
  -Lhw/shim/win -l:cudart64_12.dll -l:nvcuda.dll -static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
x86_64-w64-mingw32-gcc -O2 -shared -o hw/shim/win/cublasLt64_12.dll build/cublaslt_stub.c -static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
rm -f hw/shim/win/libnvcuda.a
gcc -O2 -Wall -Wextra -Werror test/cublas_test.c -o build/cublas_test_arc -Lhw/shim/lib -l:libcublas.so.12 -l:libcudart.so.12 -l:libcuda.so.1 -lm
x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -Werror test/cublas_test.c -o hw/shim/win/cublas_test.exe -Lhw/shim/win -l:cublas64_12.dll -l:cudart64_12.dll -static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
echo built: hw/shim/lib/libcublas.so.12 hw/shim/win/cublas64_12.dll hw/shim/win/cublas_test.exe build/cublas_test_arc
python3 - <<'PY'
import hashlib, json, os
f = lambda p: {"bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
m = {p: f(p) for p in ["build/cublas_kernels.spv", "hw/shim/win/cublas64_12.dll", "hw/shim/win/cublasLt64_12.dll", "hw/shim/win/cublas_test.exe"]}
m["source"] = "shim/cublas_kernels.cl + shim/libcublas_arc.c + test/cublas_test.c"
json.dump(m, open("hw/shim/win/MANIFEST_cublas.json", "w"), indent=1)
PY
cp build/cublas_kernels.spv hw/shim/cublas_kernels.spv
