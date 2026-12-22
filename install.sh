#!/usr/bin/env bash
# AllYolo installer for Linux (made on Ubuntu; other distributions work when python3, venv and git are there).
#
#   ./install.sh                      asks before the optional parts
#   ./install.sh --yes                no questions: the web app plus the Ultralytics models
#   ./install.sh --no-models          only the web app; install model families later on the Models page
#   ./install.sh --system             also installs the missing system packages with apt (asks for your password)
#   ./install.sh --desktop            also adds AllYolo to the applications menu
#
# It creates .venv/ in this folder with the `allyolo` command and the web app, and start.sh to run it. Nothing is
# installed system-wide except the apt packages you allow with --system. Run it again at any time: it only adds what
# is missing.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT="$(pwd)"

YES=0; MODELS=ask; SYSTEM=0; DESKTOP=ask
for a in "$@"; do
  case "$a" in
    --yes|-y) YES=1 ;;
    --no-models) MODELS=no ;;
    --models) MODELS=yes ;;
    --system) SYSTEM=1 ;;
    --desktop) DESKTOP=yes ;;
    --no-desktop) DESKTOP=no ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $a (see ./install.sh --help)"; exit 2 ;;
  esac
done

if [ -t 1 ]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; D=$'\e[2m'; N=$'\e[0m'; else B=; G=; Y=; R=; D=; N=; fi
step() { printf '\n%s== %s%s\n' "$B" "$1" "$N"; }
ok()   { printf '  %s✓%s %s\n' "$G" "$N" "$1"; }
warn() { printf '  %s!%s %s\n' "$Y" "$N" "$1"; }
fail() { printf '\n%s✗ %s%s\n' "$R" "$1" "$N"; exit 1; }
ask()  { # ask "question" default(y/n)
  local d="$2" r
  [ "$YES" = 1 ] && { [ "$d" = y ]; return; }
  [ -t 0 ] || { [ "$d" = y ]; return; }
  read -r -p "  $1 [$( [ "$d" = y ] && echo Y/n || echo y/N )] " r || true
  r="${r:-$d}"; [[ "$r" =~ ^[Yy] ]]
}

printf '%sAllYolo installer%s  %s\n' "$B" "$N" "$ROOT"

# ------------------------------------------------------------------ system programs
step "Programs this computer needs"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3 python3.9 python3.8; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then PY="$(command -v "$c")"; break; fi
done
MISSING=()
if [ -n "$PY" ]; then
  PYV="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  ok "Python $PYV ($PY)"
  "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || warn "Python 3.10 or newer is better: the zero-shot models of Auto-label need it."
  if ! "$PY" -c 'import venv, ensurepip' 2>/dev/null; then MISSING+=("python3-venv"); warn "the venv module is missing (python3-venv)"; fi
else
  MISSING+=("python3" "python3-venv"); warn "Python 3.8 or newer was not found"
fi
if command -v git >/dev/null 2>&1; then ok "git $(git --version | awk '{print $3}')"; else MISSING+=("git"); warn "git is missing: it downloads the YOLOv5, YOLOv7 and YOLOv9 code"; fi
if command -v ffmpeg >/dev/null 2>&1; then ok "ffmpeg (Utilities page, video conversion)"; else MISSING+=("ffmpeg"); warn "ffmpeg is missing: optional, for the Utilities page (cut, join, tile videos)"; fi
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  ok "NVIDIA GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1) (driver)"
else
  warn "no NVIDIA GPU found (nvidia-smi): models will run on the CPU, slowly. Install the NVIDIA driver for the GPU."
fi

if [ ${#MISSING[@]} -gt 0 ]; then
  CMD="sudo apt-get install -y ${MISSING[*]}"
  if [ "$SYSTEM" = 1 ] || { command -v apt-get >/dev/null 2>&1 && ask "Install them now with: $CMD ?" n; }; then
    command -v apt-get >/dev/null 2>&1 || fail "apt-get is not available here. Install with your package manager: ${MISSING[*]}"
    sudo apt-get update && sudo apt-get install -y "${MISSING[@]}"
    exec "$0" "$@"                                   # start again with the new programs
  fi
  for m in "${MISSING[@]}"; do
    case "$m" in python3|python3-venv) fail "Install them first: $CMD" ;; esac
  done
  warn "continuing without: ${MISSING[*]}"
fi

# ------------------------------------------------------------------ the AllYolo environment
step "AllYolo and the web app (.venv)"
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv || fail "Could not create .venv (sudo apt-get install python3-venv)"
  ok "created .venv"
fi
LOG=.venv/install.log
# OpenCV (video thumbnails, dataset checks) only when this environment has none: two OpenCV packages clash
CV=$(.venv/bin/python -c 'import cv2' 2>/dev/null || echo opencv-python-headless)
if ! { .venv/bin/python -m pip install -U pip wheel && .venv/bin/python -m pip install -e ".[web,pretty,dev]" $CV; } >"$LOG" 2>&1; then
  tail -n 25 "$LOG"; fail "pip could not install AllYolo (the full log: $LOG)"
fi
ok "allyolo $(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("allyolo"))') with FastAPI, uvicorn, NumPy, Pillow, OpenCV, rich and pytest"

# ------------------------------------------------------------------ start script and menu entry
cat > start.sh <<EOF
#!/usr/bin/env bash
# Starts the AllYolo web app (made by install.sh). Options go to "allyolo serve", e.g. ./start.sh --port 8007
cd "\$(dirname "\$(readlink -f "\$0")")"
exec .venv/bin/allyolo serve "\$@"
EOF
chmod +x start.sh
ok "start.sh: starts the web app"

if [ "$DESKTOP" = yes ] || { [ "$DESKTOP" = ask ] && [ "$YES" = 0 ] && ask "Add AllYolo to the applications menu?" n; }; then
  mkdir -p "$HOME/.local/share/applications"
  cat > "$HOME/.local/share/applications/allyolo.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=AllYolo
Comment=Train, run and compare object detectors
Exec=$ROOT/start.sh
Path=$ROOT
Terminal=true
Categories=Development;Science;
EOF
  ok "menu entry: ~/.local/share/applications/allyolo.desktop"
fi

# ------------------------------------------------------------------ first models
if [ "$MODELS" = yes ] || { [ "$MODELS" = ask ] && ask "Install the Ultralytics models now (YOLOv8 to YOLO26, RT-DETR; PyTorch, about 3 GB)?" y; }; then
  step "Ultralytics environment (envs/ultralytics)"
  .venv/bin/allyolo setup ultralytics --yes || fail "The Ultralytics environment failed; the messages above say why. Run ./install.sh again or use the Models page."
else
  warn "no models yet: open the Models page and press Install on a family."
fi

step "Done"
printf '\n  Start the web app:  %s./start.sh%s   (opens http://127.0.0.1:8000)\n' "$B" "$N"
printf '  Command line:       %ssource .venv/bin/activate%s, then %sallyolo --help%s\n' "$B" "$N" "$B" "$N"
printf '  What is ready:      %s.venv/bin/allyolo doctor%s\n\n' "$B" "$N"
