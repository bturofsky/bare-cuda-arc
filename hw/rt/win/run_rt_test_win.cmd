@echo off
rem Runtime layer R1 on Windows (Iris Xe): rt_test_win.exe through OUR cudart64_12.dll + nvcuda.dll (copied next to the
rem exe: Windows searches the application directory first). Usage: run_rt_test_win.cmd [gpu|cpu]   (default gpu)
rem PASS = every line equals evidence\rt1\rt_test_rtx8000_20261210.txt except the device-name line.
setlocal
set HERE=%~dp0
copy /y "%HERE%..\..\shim\win\nvcuda.dll" "%HERE%" >nul || exit /b 2
copy /y "%HERE%..\..\shim\win\cudart64_12.dll" "%HERE%" >nul || exit /b 2
set CUDA_ARC_DEVICE=%1
if "%CUDA_ARC_DEVICE%"=="" set CUDA_ARC_DEVICE=gpu
set CUDA_ARC_REGISTRY=%HERE%..\registry.txt
"%HERE%rt_test_win.exe" > "%HERE%rt_test_win_%CUDA_ARC_DEVICE%.txt"
set RC=%ERRORLEVEL%
type "%HERE%rt_test_win_%CUDA_ARC_DEVICE%.txt"
python -c "import sys;f=lambda p:[l for l in open(p).read().splitlines() if not l.startswith('device-name')];a,b=f(sys.argv[1]),f(sys.argv[2]);print('RT_TEST_WIN: PASS (identical to the RTX 8000, device name aside)' if a==b and len(a)==10 else 'RT_TEST_WIN: FAIL');sys.exit(0 if a==b and len(a)==10 else 1)" "%HERE%rt_test_win_%CUDA_ARC_DEVICE%.txt" "%HERE%..\..\..\evidence\rt1\rt_test_rtx8000_20261210.txt" || set RC=1
exit /b %RC%
