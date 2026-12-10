# Intel Iris Xe (i5-1135G7, Tiger Lake Gen12LP) — integrated; the first LIVE Intel host (phase 2 gate).
TARGET_NAME      = iris-xe
TARGET_GPU       = Intel Iris Xe (i5-1135G7, 80 EU)
TARGET_ARCH      = Xe-LP (Gen12LP, Tiger Lake), integrated, no XMX, no fp64
TARGET_SPIRV_ENV = spv1.5
# Raised to the device-reported CL_DEVICE_IL_VERSION SPIR-V_1.5 (laptop probe, VERIFIED.md section 15). llvm-spirv emits
# the lowest version a module needs, so every shipped artifact is still 1.0/1.1 (byte-identical rebuild, section 16).
TARGET_SPIRV_MAX = 1.5
TARGET_DRIVER    = Intel Graphics 32.0.101.7085, OpenCL 3.0 (Windows 11)
TARGET_COMPUTE   = 80 EUs, fp32 native, no fp64, no XMX; shared system memory; single allocation <= 4 GiB
TARGET_MULTI_GPU = single integrated GPU
TARGET_ROLE      = first live-hardware host — phase 2 execution gate, not a performance target
