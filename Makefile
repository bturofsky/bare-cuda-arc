# Bare CUDA Arc — v0 build.
#
# Lane 1 (hardware-free, works on any machine with the SPIR-V toolchain):
#   scan  — portability scanner: nvcc fatbin -> PTX census -> per-target feasibility
#   aot   — PTX -> LLVM IR -> opt -O2 -> llvm-spirv -> SPIR-V binary (.spv),
#           validated by Khronos spirv-val at the target's env + structural checks
#
# Lane 2 (hardware-gated, on the Arc host — auto-skips honestly elsewhere):
#   scripts/verify_arc.sh — live GPU acceptance suites (phase 2)
#
# Target pull-down:
#   make targets        list GPUs
#   make select         interactive pull-down (persists .target)
#   make aot            build + validate for the selected target
#   make aot-all        build for every registered target

include targets/registry.mk

ifneq ($(TARGET),)
ACTIVE_TARGET := $(TARGET)
else ifneq ($(wildcard .target),)
ACTIVE_TARGET := $(shell cat .target)
else
ACTIVE_TARGET := $(DEFAULT_TARGET)
endif

include targets/$(ACTIVE_TARGET).mk

LLVM_BIN ?= /opt/homebrew/opt/llvm/bin
OPT      := $(LLVM_BIN)/opt
SPIRV_T  := llvm-spirv
SPIRV_V  := spirv-val
SPIRV_D  := spirv-dis

BUILD := build/$(ACTIVE_TARGET)

.PHONY: all targets select doctor scan aot aot-all isa-cache perf-gate negative test clean shim shim-win cudart

all: doctor scan aot isa-cache perf-gate

# F5 — SPIR-V ISA-proxy performance report: translated kernel vs
# native-quality baseline, Op-instruction counts (static, non-gating until A1).
perf-gate: translator/ptx2llvm.bin
	@bash test/perf_gate.sh

# Honest-error contract under hostile inputs (translator + scanner).
negative: translator/ptx2llvm.bin scan/arcscan
	@bash test/negative_arc.sh

# F4/A2 — the program-binary ISA cache: compile once through the vendor
# driver, capture the DRIVER-COMPILED binary (CL_PROGRAM_BINARIES), cache,
# reload. Warm launches never compile IR. Honest PENDING when no device.
isa-cache: tools/isa_cache.bin
	@./tools/isa_cache.bin

tools/isa_cache.bin: tools/isa_cache.c
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -Wno-deprecated-declarations -framework OpenCL -o $@ tools/isa_cache.c

targets:
	@echo "Bare CUDA Arc — target pull-down"
	@echo "================================"
	@for t in $(TARGETS); do \
	  gpu=$$(grep -E '^TARGET_GPU' targets/$$t.mk | cut -d= -f2- | sed 's/^ *//'); \
	  arch=$$(grep -E '^TARGET_ARCH' targets/$$t.mk | cut -d= -f2- | sed 's/^ *//'); \
	  env=$$(grep -E '^TARGET_SPIRV_ENV' targets/$$t.mk | cut -d= -f2- | sed 's/^ *//'); \
	  drv=$$(grep -E '^TARGET_DRIVER' targets/$$t.mk | cut -d= -f2- | sed 's/^ *//' | cut -c1-40); \
	  mark=" "; [ "$$t" = "$(ACTIVE_TARGET)" ] && mark="*"; \
	  printf "%s %-9s %-24s %-24s %-6s %s\n" "$$mark" "$$t" "$$gpu" "$$arch" "$$env" "$$drv"; \
	done
	@echo "active: $(ACTIVE_TARGET)  (override: make TARGET=<name> ... | make select)"

select:
	@bash scripts/select_target.sh

doctor:
	@bash scripts/doctor.sh
	@echo "[doctor] active target: $(ACTIVE_TARGET) — $(TARGET_GPU) ($(TARGET_ARCH), spirv-val --target-env=$(TARGET_SPIRV_ENV))"

scan: scan/arcscan
	@./scan/arcscan fixtures/vectorAdd.real.fatbin

scan/arcscan: scan/arcscan.c
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -DHAVE_ZSTD -I/opt/homebrew/include -o $@ scan/arcscan.c -lz -L/opt/homebrew/lib -lzstd

aot: translator/ptx2llvm.bin build/spv_interface $(BUILD)
	@mkdir -p $(BUILD)
	@./translator/ptx2llvm.bin fixtures/vectorAdd.ptx _Z9vectorAddPKfS0_Pfi > $(BUILD)/vectorAdd.ll
	@$(OPT) -O2 -vectorize-slp=false -vectorize-loops=false -o $(BUILD)/vectorAdd.opt.ll $(BUILD)/vectorAdd.ll 2>$(BUILD)/opt.log; \
	rc=$$?; grep -v "failed to create target machine" $(BUILD)/opt.log || true; exit $$rc
	@$(SPIRV_T) $(if $(TARGET_SPIRV_MAX),--spirv-max-version=$(TARGET_SPIRV_MAX)) $(BUILD)/vectorAdd.opt.ll -o $(BUILD)/vectorAdd.spv
	@build/spv_interface $(BUILD)/vectorAdd.spv $(BUILD)/vectorAdd.spv 2>/dev/null
	@$(SPIRV_V) --target-env $(TARGET_SPIRV_ENV) $(BUILD)/vectorAdd.spv
	@bash test/validate_spv.sh $(SPIRV_D) $(BUILD)/vectorAdd.spv \
	    "$(TARGET_NAME)" "$(TARGET_GPU)" "$(TARGET_SPIRV_ENV)" "_Z9vectorAddPKfS0_Pfi"

aot-all:
	@for t in $(TARGETS); do echo "== target: $$t =="; $(MAKE) --no-print-directory TARGET=$$t aot || exit 1; done

test: all
	@bash test/run_tests.sh

translator/ptx2llvm.bin: translator/ptx2llvm.c translator/ptx2llvm_main.c
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -o $@ translator/ptx2llvm.c translator/ptx2llvm_main.c

clean:
	rm -rf build scan/arcscan translator/ptx2llvm.bin

$(BUILD):
	mkdir -p $(BUILD)

# libcuda_arc: the CUDA driver API (CUDA logic) over a backend table: Intel OpenCL (backend_opencl.c) and Level Zero
# (backend_l0.c). Linux build; needs OpenCL 3.0 headers; the OpenCL ICD loader and ze_loader are loaded at run time.
SHIM_SRC := shim/libcuda_arc.c shim/backend_opencl.c shim/backend_l0.c
SHIM_DEP := $(SHIM_SRC) shim/bca_backend.h host/ze_api.h
shim: $(SHIM_DEP)
	@mkdir -p hw/shim/lib
	$(CC) -O2 -Wall -Wextra -Werror -shared -fPIC -fvisibility=hidden -Wl,-soname,libcuda.so.1 -o hw/shim/lib/libcuda.so.1 $(SHIM_SRC) -ldl

# libcudart_arc: the CUDA runtime API (what nvcc's host code and llama.cpp call), our own code over libcuda_arc.
# Symbols carry the libcudart.so.12 version node, as binaries linked against CUDA 12's runtime require.
cudart: shim/libcudart_arc.c shim/libcudart_arc.map shim
	$(CC) -O2 -Wall -Wextra -Werror -shared -fPIC -fvisibility=hidden -Wl,-soname,libcudart.so.12 -Wl,--version-script=shim/libcudart_arc.map -o hw/shim/lib/libcudart.so.12 shim/libcudart_arc.c -Lhw/shim/lib -l:libcuda.so.1

# nvcuda.dll for Windows (MinGW-w64 cross-compile; OpenCL + Level Zero headers only, OpenCL.dll / ze_loader.dll are
# loaded at run time). scripts/build_shim_win.sh wraps this, adds shim_suite.exe and writes hw/shim/win/MANIFEST.json.
shim-win: $(SHIM_DEP) shim/libcudart_arc.c
	@mkdir -p hw/shim/win build/clinc
	@ln -sfn $(CL_HEADERS) build/clinc/CL
	x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -Werror -shared -Ibuild/clinc -o hw/shim/win/nvcuda.dll $(SHIM_SRC) -Wl,--out-implib,hw/shim/win/libnvcuda.a -static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
	x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -Werror -shared -o hw/shim/win/cudart64_12.dll shim/libcudart_arc.c -Lhw/shim/win -lnvcuda -static-libgcc -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
# only the CL/ headers dir: -I/usr/include would pull glibc headers into the MinGW build
CL_HEADERS ?= /usr/include/CL

# device printf host side (C): CLI used by the harness; shim/bca_printf.c also links into libcuda_arc / nvcuda.dll
build/bca_printf: shim/bca_printf.c shim/bca_printf.h tools/bca_printf_main.c
	@mkdir -p build
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -o $@ shim/bca_printf.c tools/bca_printf_main.c

# SPIR-V >= 1.4 interface completion (llvm-spirv omits UniformConstant vars it creates for memset/memcpy lowering)
build/spv_interface: tools/spv_interface.c
	@mkdir -p build
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -o $@ tools/spv_interface.c

