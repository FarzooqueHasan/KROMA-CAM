@echo off
REM Run from "x64 Native Tools Command Prompt for VS" (VS 2022 + Windows 11 SDK, C++ desktop workload).
REM Optional argument: platform toolset, default v143 (use v145 for Visual Studio 2026).
setlocal
cd /d "%~dp0"
set "TOOLSET=%~1"
if "%TOOLSET%"=="" set "TOOLSET=v143"
if not exist native\out mkdir native\out

set "NUGET=nuget"
where nuget >nul 2>nul
if errorlevel 1 (
  powershell -NoProfile -Command "Invoke-WebRequest https://dist.nuget.org/win-x86-commandline/latest/nuget.exe -OutFile native\nuget.exe"
  set "NUGET=native\nuget.exe"
)
"%NUGET%" restore native\source\packages.config -PackagesDirectory native\packages || exit /b 1

msbuild native\source\VCamSampleSource.vcxproj /nologo /m /p:Configuration=Release /p:Platform=x64 /p:PlatformToolset=%TOOLSET% /p:OutDir="%~dp0native\out\\" || exit /b 1

pushd native\host
cl /nologo /O2 /EHsc /MT /DUNICODE /D_UNICODE kromacam_host.cpp /Fe:..\out\kromacam_host.exe /link mfplat.lib mf.lib mfuuid.lib mfsensorgroup.lib ole32.lib || (popd & exit /b 1)
popd
echo Native build OK: native\out\VCamSampleSource.dll and kromacam_host.exe
