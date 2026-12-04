@echo off
rem Play DadTainment on a laptop or PC (e.g. connected to the TV by HDMI)
rem with its webcam. The engine reads the webcam and tracks the players on
rem the GPU itself (src/pose/desktop): no Python or other program.
rem Needs:
rem   - a release build (cargo build --release);
rem   - the laptop pose models in tools\pose_onnx (tools/npu/README.md,
rem     "Laptop models");
rem   - ONNX Runtime's DirectML build: fetched once from Microsoft's NuGet
rem     packages by tools\fetch_onnxruntime.ps1 (pinned, SHA-256 and
rem     signature checked) when missing.
rem Usage: play_laptop.cmd [camera] [gpu|cpu]
rem   camera: an index in Media Foundation's order or part of the camera's
rem   name (default 0; e.g. C920 for a Logitech on top of the TV). The log
rem   (%TEMP%\dadtainment\engine.log) lists the cameras.
setlocal
cd /d "%~dp0.."
set CAM=%1
if "%CAM%"=="" set CAM=0
set DEVICE=%2
if "%DEVICE%"=="" set DEVICE=gpu
rem A copy of the engine, so a rebuild can't lock or replace it mid-game.
set PLAY=%TEMP%\dadtainment
if not exist "%PLAY%" mkdir "%PLAY%"
copy /y target\release\dadtainment.exe "%PLAY%\dadtainment.exe" >nul || goto :failed
if not exist target\onnxruntime-dml\onnxruntime.dll (
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\fetch_onnxruntime.ps1 || goto :failed
)
copy /y target\onnxruntime-dml\onnxruntime.dll "%PLAY%" >nul || goto :failed
copy /y target\onnxruntime-dml\DirectML.dll "%PLAY%" >nul || goto :failed
for %%m in (pose_detector.onnx pose_landmarks.onnx movenet_multipose_512x288.onnx) do (
    copy /y tools\pose_onnx\%%m "%PLAY%" >nul || goto :failed
)
rem Its own pose port, so test renders running on the same PC never take it.
set DAD_POSE_PORT=7879
set DAD_FULLSCREEN=1
if /i not "%CAM%"=="none" set DAD_CAMERA=%CAM%
set DAD_POSE_DEVICE=%DEVICE%
rem Keep the camera at 30 fps in a dim room (a darker image, but smooth
rem movement); webcams otherwise halve their rate for longer exposures.
set DAD_CAMERA_KEEP_FPS=1
rem Frame and pose timing every 2 s (camera rate, inference, delay), for
rem tuning.
set DAD_STATS=%PLAY%\stats.log
rem From the checkout (profiles, installed games); the DLLs and models are
rem found next to the engine.
start "DadTainment" /min cmd /c ""%PLAY%\dadtainment.exe" > "%PLAY%\engine.log" 2>&1"
exit /b 0

:failed
echo play_laptop: setup failed (see above).
exit /b 1
