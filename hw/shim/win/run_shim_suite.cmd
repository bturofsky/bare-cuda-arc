@echo off
rem Bare CUDA Arc on Windows: run the UNMODIFIED CUDA driver-API program shim_suite.exe on the Intel GPU.
rem nvcuda.dll sits next to the .exe, and Windows searches the application directory before System32, so the
rem program loads libcuda_arc instead of NVIDIA's driver. Nothing is installed; nothing is left running.
rem Usage (from the repo root):  hw\shim\win\run_shim_suite.cmd [gpu|cpu]
setlocal
set "ROOT=%~dp0..\..\.."
set "CUDA_ARC_REGISTRY=%ROOT%\hw\shim\registry.txt"
set "CUDA_ARC_DEVICE=%1"
if "%CUDA_ARC_DEVICE%"=="" set "CUDA_ARC_DEVICE=gpu"
"%~dp0shim_suite.exe" "%ROOT%\fixtures\shim\shim_kernels.ptx"
exit /b %ERRORLEVEL%
