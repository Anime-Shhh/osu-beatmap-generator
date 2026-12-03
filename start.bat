@echo off
rem osu-gen (v3 beta), an osu! beatmap generator, for Windows.
rem The first run installs everything into this folder (about 3 GB with GPU support); later runs just start.
rem To uninstall, delete this folder and the osu-gen shortcuts on the desktop and in the Start menu.
setlocal
title osu-gen
cd /d "%~dp0"
set "OSUGEN_DIR=%~dp0"
set "UV_VERSION=0.13.9"
set "UV_SHA256=edd61f7f5728a56cc62455386661860bdfc7bab65872f39b0c25bdcc1d8e1beb"
set "TORCH_VERSION=2.10.0"
set "UV=%~dp0tools\uv.exe"
set "PY=%~dp0.venv\Scripts\python.exe"
set "UV_PYTHON_INSTALL_DIR=%~dp0tools\python"
set "UV_CACHE_DIR=%~dp0tools\cache"
set PYTHONUNBUFFERED=1
rem A stalled connection fails and retries instead of hanging forever.
set "UV_HTTP_TIMEOUT=60"
set "UV_HTTP_RETRIES=5"
rem An update downloaded in the app is installed first, then this launcher starts again from the new version.
rem It is one line on purpose: cmd has read all of it before the update replaces this file.
if exist "update\staged.json" if exist "%PY%" ("%PY%" -m src.v3.app.update apply & "%~f0" %* & exit /b)
if exist ".venv\installed.ok" goto update

echo First run: installing Python, PyTorch and the app into this folder. This takes a few minutes.
if exist "%UV%" goto have_uv
if not exist tools mkdir tools
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/download/%UV_VERSION%/uv-x86_64-pc-windows-msvc.zip' -OutFile 'tools\uv.zip'; if ((Get-FileHash 'tools\uv.zip' -Algorithm SHA256).Hash.ToLower() -ne '%UV_SHA256%') { throw 'uv download failed its checksum' }; Expand-Archive -Force 'tools\uv.zip' 'tools'; Remove-Item 'tools\uv.zip'"
if errorlevel 1 goto fail
:have_uv
if exist ".venv" rmdir /s /q ".venv"
"%UV%" venv --managed-python --python 3.12 .venv
if errorlevel 1 goto fail
call :torch
if errorlevel 1 goto fail
"%UV%" pip install --python "%PY%" -r requirements-app.txt
if errorlevel 1 goto fail
copy /y requirements-app.txt ".venv\requirements.installed" >nul
echo ok> ".venv\installed.ok"
goto run

:update
rem After an update, install what the new version needs: another PyTorch (rare and large) or other packages (quick).
set "HAVE_TORCH="
if exist ".venv\torch.installed" set /p HAVE_TORCH=<".venv\torch.installed"
if not defined HAVE_TORCH echo %TORCH_VERSION%> ".venv\torch.installed"
if not defined HAVE_TORCH set "HAVE_TORCH=%TORCH_VERSION%"
if "%HAVE_TORCH%"=="%TORCH_VERSION%" goto packages
echo This version of osu-gen needs PyTorch %TORCH_VERSION%. Downloading it once...
call :torch
if errorlevel 1 goto fail
:packages
fc /b requirements-app.txt ".venv\requirements.installed" >nul 2>&1
if not errorlevel 1 goto run
echo Updating the app's packages...
"%UV%" pip install --python "%PY%" -r requirements-app.txt
if errorlevel 1 goto fail
copy /y requirements-app.txt ".venv\requirements.installed" >nul

:run
if not exist ".venv\shortcut.ok" call :shortcut
rem One line, so an in-app update can replace this file while osu-gen is running.
("%PY%" -m src.v3.app %*) & (if errorlevel 1 pause) & exit /b

:torch
rem PyTorch is one 2.9 GB file (GPU build) or 114 MB (CPU build). curl downloads it with resume and stall
rem detection; uv streams it over one connection that can stall for good on a flaky link.
set "TORCH_VARIANT=cpu"
set "TORCH_BYTES=113671330"
set "TORCH_SHA=21cb5436978ef47c823b7a813ff0f8c2892e266cfe0f1d944879b5fba81bf4e1"
nvidia-smi -L >nul 2>&1
if errorlevel 1 goto torch_vars
set "TORCH_VARIANT=cu128"
set "TORCH_BYTES=2867409626"
set "TORCH_SHA=fbde8f6a9ec8c76979a0d14df21c10b9e5cab6f0d106a73ca73e2179bc597cae"
:torch_vars
set "TORCH_INDEX=https://download.pytorch.org/whl/%TORCH_VARIANT%"
set "TORCH_FILE=torch-%TORCH_VERSION%+%TORCH_VARIANT%-cp312-cp312-win_amd64.whl"
set "TORCH_URL=%TORCH_INDEX%/torch-%TORCH_VERSION%%%2B%TORCH_VARIANT%-cp312-cp312-win_amd64.whl"
set "WHEELS=%~dp0tools\wheels"
if not exist "%WHEELS%" mkdir "%WHEELS%"
where curl.exe >nul 2>&1
if errorlevel 1 goto torch_uv
if "%TORCH_VARIANT%"=="cu128" (echo Downloading PyTorch with GPU support, 2.9 GB. This is the big one.) else (echo Downloading PyTorch, 114 MB.)
set /a TRIES=0
:torch_dl
call :torch_check
if not errorlevel 1 goto torch_install
set /a TRIES+=1
if %TRIES% gtr 40 exit /b 1
if %TRIES% gtr 1 echo.
if %TRIES% gtr 1 echo Connection dropped; resuming the download (attempt %TRIES%)...
curl.exe -L --fail --connect-timeout 20 --speed-limit 51200 --speed-time 30 -C - -o "%WHEELS%\%TORCH_FILE%.part" "%TORCH_URL%"
goto torch_dl
:torch_install
echo Installing PyTorch...
"%UV%" pip install --python "%PY%" "%WHEELS%\%TORCH_FILE%" --index-url "%TORCH_INDEX%"
if errorlevel 1 exit /b 1
goto torch_ok
:torch_uv
echo Installing PyTorch from %TORCH_INDEX%
"%UV%" pip install --python "%PY%" "torch==%TORCH_VERSION%" --index-url "%TORCH_INDEX%"
if errorlevel 1 exit /b 1
:torch_ok
echo %TORCH_VERSION%> ".venv\torch.installed"
if exist "%WHEELS%" rmdir /s /q "%WHEELS%"
exit /b 0

:torch_check
rem Succeeds once the download is complete and matches its checksum (then renames it). A finished but corrupt
rem file is deleted so the next attempt starts over; an unfinished one is left for curl to resume.
if exist "%WHEELS%\%TORCH_FILE%" exit /b 0
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = Join-Path $env:WHEELS ($env:TORCH_FILE + '.part'); if (-not (Test-Path -LiteralPath $p)) { exit 1 }; $n = (Get-Item -LiteralPath $p).Length; if ($n -lt [int64]$env:TORCH_BYTES) { exit 1 }; Write-Host 'Checking the download...'; if ($n -eq [int64]$env:TORCH_BYTES -and (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() -eq $env:TORCH_SHA) { Move-Item -LiteralPath $p -Destination (Join-Path $env:WHEELS $env:TORCH_FILE) -Force; exit 0 }; Remove-Item -LiteralPath $p; Write-Host 'The download was corrupted; starting it again.'; exit 1"
exit /b %errorlevel%

:shortcut
rem Once per install: add an osu-gen shortcut to the desktop and the Start menu, so Windows search finds it too.
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $w = New-Object -ComObject WScript.Shell; foreach ($f in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) { $s = $w.CreateShortcut((Join-Path $f 'osu-gen.lnk')); $s.TargetPath = Join-Path $env:OSUGEN_DIR 'start.bat'; $s.WorkingDirectory = $env:OSUGEN_DIR; $s.IconLocation = (Join-Path $env:OSUGEN_DIR 'src\v3\app\osu-gen.ico') + ',0'; $s.Description = 'osu-gen: turn a song into an osu! beatmap'; $s.Save() }; Write-Host 'Added an osu-gen shortcut to your desktop and Start menu.' } catch { Write-Host 'Could not add a desktop shortcut. You can always start osu-gen with start.bat.' }"
echo ok> ".venv\shortcut.ok"
exit /b 0

:fail
echo.
echo Installation failed. Check your internet connection, then run start.bat again.
pause
exit /b 1
