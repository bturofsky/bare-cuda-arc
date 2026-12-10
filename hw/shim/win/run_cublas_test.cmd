@echo off
rem libcublas_arc on Windows (Iris Xe): cublas_test.exe through OUR cublas64_12.dll + cudart64_12.dll + nvcuda.dll.
rem Usage: run_cublas_test.cmd [gpu^|cpu]. PASS = "CUBLAS TEST: PASS (0 failures)" and "refusal StrsmBatched LEFT: status=15";
rem red control: "run_cublas_test.cmd gpu --red" must report 8 failures.
setlocal
set CUDA_ARC_DEVICE=%1
if "%CUDA_ARC_DEVICE%"=="" set CUDA_ARC_DEVICE=gpu
"%~dp0cublas_test.exe" %2
exit /b %ERRORLEVEL%
