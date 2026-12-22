<#
  AllYolo installer for Windows 10 and 11.

    install.bat                       double-click: asks before the optional parts
    install.bat -Yes                  no questions: the web app plus the Ultralytics models
    install.bat -NoModels             only the web app; install model families later on the Models page
    install.bat -Programs             also installs missing programs (Python, Git, FFmpeg) with winget

  It creates .venv\ in this folder with the `allyolo` command and the web app, start.bat to run it and, if you want,
  a desktop shortcut. Run it again at any time: it only adds what is missing.
#>
param([switch]$Yes, [switch]$NoModels, [switch]$Models, [switch]$Programs, [switch]$Shortcut, [switch]$NoShortcut)

$ErrorActionPreference = "Continue"     # native programs report through $LASTEXITCODE; "Stop" would turn their stderr into errors
Set-Location -LiteralPath $PSScriptRoot
$Root = (Get-Location).Path
$env:PYTHONUTF8 = "1"

function Step($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor White }
function Ok($t)   { Write-Host "  [ok] $t" -ForegroundColor Green }
function Warn($t) { Write-Host "  [!]  $t" -ForegroundColor Yellow }
function Fail($t) { Write-Host ""; Write-Host "  [x]  $t" -ForegroundColor Red; Write-Host ""; Read-Host "Press Enter to close" | Out-Null; exit 1 }
function Ask($q, [bool]$default) {
  if ($Yes) { return $default }
  $hint = if ($default) { "[Y/n]" } else { "[y/N]" }
  $r = Read-Host "  $q $hint"
  if ([string]::IsNullOrWhiteSpace($r)) { return $default }
  return $r.Trim().ToLower().StartsWith("y")
}
function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function Refresh-Path {
  $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}

Write-Host "AllYolo installer  $Root" -ForegroundColor White

# ------------------------------------------------------------------ programs
Step "Programs this computer needs"

function Find-Python {
  # the py launcher first (python.org installs), then python on PATH (not the Microsoft Store stub)
  foreach ($v in "3.12", "3.11", "3.10", "3.13", "3.9", "3.8") {
    if (Have "py") {
      $p = & py "-$v" -c "import sys; print(sys.executable)" 2>$null
      if ($LASTEXITCODE -eq 0 -and $p) { return $p.Trim() }
    }
  }
  if (Have "python") {
    $p = & python -c "import sys; print(sys.executable) if sys.version_info >= (3, 8) else sys.exit(1)" 2>$null
    if ($LASTEXITCODE -eq 0 -and $p -and ($p -notmatch "WindowsApps")) { return $p.Trim() }
  }
  return $null
}

$missing = @()
$py = Find-Python
if ($py) {
  $pyv = & $py -c "import sys; print('%d.%d' % sys.version_info[:2])"
  Ok "Python $pyv ($py)"
  & $py -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
  if ($LASTEXITCODE -ne 0) { Warn "Python 3.10 or newer is better: the zero-shot models of Auto-label need it." }
} else { $missing += "Python.Python.3.12"; Warn "Python 3.8 or newer was not found" }
if (Have "git") { Ok ("git " + ((git --version) -replace "git version ", "")) } else { $missing += "Git.Git"; Warn "Git is missing: it downloads the YOLOv5, YOLOv7 and YOLOv9 code" }
if (Have "ffmpeg") { Ok "FFmpeg (Utilities page, video conversion)" } else { $missing += "Gyan.FFmpeg"; Warn "FFmpeg is missing: optional, for the Utilities page" }
if (Have "nvidia-smi") {
  $gpu = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>$null | Select-Object -First 1)
  if ($gpu) { Ok "NVIDIA GPU: $gpu (driver)" } else { Warn "nvidia-smi did not answer: models may run on the CPU" }
} else { Warn "no NVIDIA GPU found (nvidia-smi): models will run on the CPU, slowly. Install the NVIDIA driver for the GPU." }

if ($missing.Count -gt 0) {
  if (Have "winget") {
    $list = $missing -join ", "
    if ($Programs -or (Ask "Install them now with winget ($list)?" $true)) {
      foreach ($id in $missing) {
        Write-Host "  winget install $id"
        & winget install -e --id $id --accept-package-agreements --accept-source-agreements --silent
      }
      Refresh-Path
      $py = Find-Python
    }
  } else {
    Warn "winget is not available: install the missing programs by hand (python.org, git-scm.com, ffmpeg.org)."
  }
  if (-not $py) { Fail "Python is needed. Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run install.bat again." }
}

# ------------------------------------------------------------------ the AllYolo environment
Step "AllYolo and the web app (.venv)"
$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
  & $py -m venv .venv
  if ($LASTEXITCODE -ne 0) { Fail "Could not create .venv with $py" }
  Ok "created .venv"
}
$log = Join-Path $Root ".venv\install.log"
& $venvPy -c "import cv2" 2>$null
$cv = if ($LASTEXITCODE -ne 0) { @("opencv-python-headless") } else { @() }
& $venvPy -m pip install -U pip wheel *> $log
if ($LASTEXITCODE -eq 0) { & $venvPy -m pip install -e ".[web,pretty,dev]" @cv *>> $log }
if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 25; Fail "pip could not install AllYolo (the full log: $log)" }
$ver = & $venvPy -c "import importlib.metadata as m; print(m.version('allyolo'))"
Ok "allyolo $ver with FastAPI, uvicorn, NumPy, Pillow, OpenCV, rich and pytest"

# ------------------------------------------------------------------ start script and shortcut
@"
@echo off
rem Starts the AllYolo web app (made by install.ps1). Options go to "allyolo serve", e.g. start.bat --port 8007
cd /d "%~dp0"
".venv\Scripts\allyolo.exe" serve %*
if errorlevel 1 pause
"@ | Set-Content -Encoding ASCII -Path (Join-Path $Root "start.bat")
Ok "start.bat: starts the web app"

if ($Shortcut -or ((-not $NoShortcut) -and (-not $Yes) -and (Ask "Put an AllYolo shortcut on the desktop?" $true))) {
  $ws = New-Object -ComObject WScript.Shell
  $lnk = $ws.CreateShortcut((Join-Path ([Environment]::GetFolderPath("Desktop")) "AllYolo.lnk"))
  $lnk.TargetPath = Join-Path $Root "start.bat"
  $lnk.WorkingDirectory = $Root
  $lnk.Description = "Train, run and compare object detectors"
  $lnk.Save()
  Ok "desktop shortcut: AllYolo"
}

# ------------------------------------------------------------------ first models
$wantModels = if ($NoModels) { $false } elseif ($Models) { $true } else { Ask "Install the Ultralytics models now (YOLOv8 to YOLO26, RT-DETR; PyTorch, about 3 GB)?" $true }
if ($wantModels) {
  Step "Ultralytics environment (envs\ultralytics)"
  & (Join-Path $Root ".venv\Scripts\allyolo.exe") setup ultralytics --yes
  if ($LASTEXITCODE -ne 0) { Fail "The Ultralytics environment failed; the messages above say why. Run install.bat again or use the Models page." }
} else {
  Warn "no models yet: open the Models page and press Install on a family."
}

Step "Done"
Write-Host ""
Write-Host "  Start the web app:  start.bat  (or the desktop shortcut; opens http://127.0.0.1:8000)"
Write-Host "  Command line:       .venv\Scripts\activate, then allyolo --help"
Write-Host "  What is ready:      .venv\Scripts\allyolo doctor"
Write-Host ""
if (-not $Yes) { Read-Host "Press Enter to close" | Out-Null }
