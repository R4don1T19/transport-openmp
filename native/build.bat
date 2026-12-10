@echo off
rem Build the OpenMP solver DLL with the bundled w64devkit toolchain.
setlocal
set PATH=C:\Users\user\Deepseek\tools\w64devkit\bin;%PATH%
cd /d "%~dp0"
gcc -O3 -march=native -fopenmp -shared -static -o transport_omp.dll transport_omp.c
if errorlevel 1 (
  echo build failed
  exit /b 1
)
echo built transport_omp.dll
