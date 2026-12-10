# Intel Iris Xe (i5-1135G7, Tiger Lake Gen12LP) — integrated; the first LIVE Intel host (phase 2 gate).
TARGET_NAME      = iris-xe
TARGET_GPU       = Intel Iris Xe (i5-1135G7, 80 EU)
TARGET_ARCH      = Xe-LP (Gen12LP, Tiger Lake), integrated, no XMX, no fp64
TARGET_SPIRV_ENV = spv1.2
# Conservative cap until the live probe reads CL_DEVICE_IL_VERSION (raise it then, recorded in VERIFIED.md).
TARGET_SPIRV_MAX = 1.2
TARGET_DRIVER    = Intel Graphics 32.0.101.7085, OpenCL 3.0 (Windows 11)
TARGET_COMPUTE   = 80 EUs, fp32 native, no fp64, no XMX; shared system memory; single allocation <= 4 GiB
TARGET_MULTI_GPU = single integrated GPU
TARGET_ROLE      = first live-hardware host — phase 2 execution gate, not a performance target
