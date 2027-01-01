#!/bin/bash
# Fluxxen on Linux, or on a rented GPU. On Windows, use setup.bat.
#
#   ./setup.sh                 install if needed, then start
#   ./setup.sh install         install or repair the packages (safe to run again, for example after an update)
#   ./setup.sh start [opts]    start it; options go to scripts/launch.py, such as --port 7861 or --copy Q6
#   ./setup.sh update          get the latest code from GitHub and update the packages
#   ./setup.sh info            show the address and login details again (rented machines)
#   ./setup.sh help            list the start options
#
# On a rented machine (one with /workspace) it listens for outside connections, keeps models in /workspace/models
# and always asks for a password: set FLUXXEN_PASSWORD to choose it, otherwise one is made up and kept in password.txt.
# Logs go in /workspace/logs there, or logs/ here.
set -eo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
VENV="$HERE/venv"
PORT=7860

if [ -d /workspace ]; then LOGS=/workspace/logs; RENTED=1; else LOGS="$HERE/logs"; RENTED=0; fi
MODE="${1:-auto}"
[ $# -gt 0 ] && shift
case "$MODE" in -*) set -- "$MODE" "$@"; MODE=auto ;; esac  # ./setup.sh --port 7861 starts with that option

install() {
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null; then
    echo "Installing uv, which manages Python for Fluxxen..."
    if command -v curl >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh
    else wget -qO- https://astral.sh/uv/install.sh | sh; fi
  fi
  [ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
  "$VENV/bin/python" scripts/install_packages.py
  [ -d .venv ] && echo "The old .venv folder isn't used any more. Delete it to free the space: rm -rf .venv"
  echo
  echo "Fluxxen is installed. Start it with: ./setup.sh start"
}

password() {
  if [ -n "$FLUXXEN_PASSWORD" ]; then echo "$FLUXXEN_PASSWORD"; return; fi
  if [ ! -s password.txt ]; then
    python3 -c "import secrets; print(secrets.token_urlsafe(9))" > password.txt 2>/dev/null \
      || head -c 12 /dev/urandom | base64 | tr -d '/+=' > password.txt
    chmod 600 password.txt
  fi
  cat password.txt
}

start() {
  [ -f "$VENV/.installed" ] || install
  if [ "$RENTED" = 1 ]; then
    FLUXXEN_PASSWORD="$(password)"
    export FLUXXEN_PASSWORD
    exec "$VENV/bin/python" scripts/launch.py --listen --models-dir /workspace/models "$@"
  fi
  exec "$VENV/bin/python" scripts/launch.py --open "$@"
}

info() {
  if [ "$RENTED" != 1 ]; then echo "Fluxxen runs at http://127.0.0.1:$PORT on this computer."; return; fi
  local address="http://<this machine's address>:$PORT"
  [ -n "$PUBLIC_IPADDR" ] && [ -n "$(printenv VAST_TCP_PORT_$PORT)" ] && address="http://$PUBLIC_IPADDR:$(printenv VAST_TCP_PORT_$PORT)"
  echo "Open:      $address  (http, not https)"
  echo "User name: fluxxen"
  echo "Password:  $(password)"
}

update() {
  git pull --ff-only
  install
}

run_logged() {  # run a mode, copying everything it prints to a log file
  mkdir -p "$LOGS"
  "$@" 2>&1 | tee "$LOGS/fluxxen_${MODE}_$(date +%Y%m%d-%H%M%S).log"
}

case "$MODE" in
  auto)    [ -f "$VENV/.installed" ] || run_logged install; run_logged start "$@" ;;
  install) run_logged install ;;
  start)   run_logged start "$@" ;;
  update)  run_logged update ;;
  info)    info ;;
  help|-h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; echo; [ -x "$VENV/bin/python" ] && "$VENV/bin/python" scripts/launch.py --help ;;
  *) echo "Unknown mode '$MODE'. Use install, start, update, info or help."; exit 1 ;;
esac
