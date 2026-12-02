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
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
nvidia-smi -L >nul 2>&1 && set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
echo Installing PyTorch from %TORCH_INDEX%
"%UV%" pip install --python "%PY%" "torch==%TORCH_VERSION%" --index-url "%TORCH_INDEX%"
if errorlevel 1 goto fail
"%UV%" pip install --python "%PY%" -r requirements-app.txt
if errorlevel 1 goto fail
copy /y requirements-app.txt ".venv\requirements.installed" >nul
echo ok> ".venv\installed.ok"
goto run

:update
rem After an update of this folder, install any packages the new version needs (quick).
fc /b requirements-app.txt ".venv\requirements.installed" >nul 2>&1
if not errorlevel 1 goto run
echo Updating the app's packages...
"%UV%" pip install --python "%PY%" -r requirements-app.txt
if errorlevel 1 goto fail
copy /y requirements-app.txt ".venv\requirements.installed" >nul

:run
if not exist ".venv\shortcut.ok" call :shortcut
"%PY%" -m src.v3.app %*
if errorlevel 1 pause
exit /b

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
