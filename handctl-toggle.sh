#!/usr/bin/env bash
# handctl-toggle.sh - collegato a Super+Spazio.
#   1a pressione: avvia handctl e sposta la finestra di monitoraggio sul workspace 19
#   2a pressione: chiude handctl
# Opzioni: HANDCTL_WORKSPACE=19  HANDCTL_ARGS="--dry-run"
set -u
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
RUN="${XDG_RUNTIME_DIR:-/tmp}"
PIDFILE="$RUN/handctl.pid"
LOG="$RUN/handctl.log"
WS="${HANDCTL_WORKSPACE:-19}"
TITLE="handctl"

notify() { command -v notify-send >/dev/null && notify-send -a handctl -t 2000 "handctl" "$1"; }

wm() {
  if [ -n "${HYPRLAND_INSTANCE_SIGNATURE:-}" ]; then echo hyprland
  elif [ -n "${SWAYSOCK:-}" ]; then echo sway
  elif [ -n "${NIRI_SOCKET:-}" ]; then echo niri
  elif [ -n "${I3SOCK:-}" ] || { command -v i3-msg >/dev/null && i3-msg -t get_version >/dev/null 2>&1; }; then echo i3
  else echo "${XDG_CURRENT_DESKTOP:-sconosciuto}"; fi
}

if [ "${1:-}" = "--info" ]; then echo "window manager: $(wm)"; exit 0; fi

# --- gia' in esecuzione? allora chiudi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  kill "$(cat "$PIDFILE")"
  rm -f "$PIDFILE"
  notify "fermato"
  exit 0
fi

# --- avvio
cd "$DIR" || exit 1
export QT_QPA_PLATFORM=xcb      # la finestra di OpenCV usa X11/XWayland
# shellcheck disable=SC2086
nohup "$DIR/.venv/bin/python" -u -m handctl run -v ${HANDCTL_ARGS:-} >"$LOG" 2>&1 &
echo $! >"$PIDFILE"
notify "avviato: finestra sul workspace $WS"

# --- sposta la finestra sul workspace $WS appena compare (max ~15 s)
WM="$(wm)"
for _ in $(seq 1 75); do
  sleep 0.2
  kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { notify "errore all'avvio: vedi $LOG"; rm -f "$PIDFILE"; exit 1; }
  case "$WM" in
    hyprland)
      ADDR=$(hyprctl clients -j 2>/dev/null | "$DIR/.venv/bin/python" -c '
import json, sys
for c in json.load(sys.stdin):
    if c.get("title") == "handctl":
        print(c["address"]); break' 2>/dev/null)
      [ -n "$ADDR" ] || continue
      # Hyprland >= 0.55 con hyprland.lua: dispatch in Lua; altrimenti sintassi classica
      OUT=$(hyprctl dispatch "hl.dsp.window.move({ workspace = $WS, window = \"address:$ADDR\", follow = false })" 2>&1)
      case "$OUT" in
        *ok*) ;;
        *) hyprctl dispatch movetoworkspacesilent "$WS,address:$ADDR" >/dev/null 2>&1 ;;
      esac
      exit 0 ;;
    sway)
      swaymsg -t get_tree | grep -qE "\"name\": *\"$TITLE\"" || continue
      swaymsg "[title=\"^$TITLE\$\"] move container to workspace number $WS" >/dev/null; exit 0 ;;
    i3)
      i3-msg -t get_tree | grep -qE "\"name\": *\"$TITLE\"" || continue
      i3-msg "[title=\"^$TITLE\$\"] move container to workspace number $WS" >/dev/null; exit 0 ;;
    *)
      exit 0 ;;   # desktop non tiling: la finestra resta dov'e'
  esac
done
