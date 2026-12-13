@echo off
REM Packs the Electron app + native files into app\dist\KROMA CAM Setup *.exe
setlocal
cd /d "%~dp0"
if not exist app\native mkdir app\native
copy /y native\out\VCamSampleSource.dll app\native\ || exit /b 1
copy /y native\out\kromacam_host.exe app\native\ || exit /b 1
cd app
call npm install || exit /b 1
call npm run dist || exit /b 1
echo Installer is in app\dist
