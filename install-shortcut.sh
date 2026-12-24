#!/usr/bin/env bash
# install-shortcut.sh - collega Super+Spazio a handctl-toggle.sh nel tuo window manager.
# Fa un backup della configurazione, disattiva (commentandola) un'eventuale scorciatoia
# Super+Spazio gia' presente e ricarica il window manager.
set -euo pipefail
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
TOGGLE="$DIR/handctl-toggle.sh"
chmod +x "$TOGGLE"
MARK="# handctl: Super+Spazio avvia/chiude il riconoscimento gesti"
STAMP="$(date +%Y%m%d-%H%M%S)"
WM="$("$TOGGLE" --info | sed 's/.*: //')"
echo "window manager rilevato: $WM"

backup() { cp "$1" "$1.bak-handctl-$STAMP"; echo "  backup: $1.bak-handctl-$STAMP"; }

# commenta le righe che corrispondono a $2 nei file passati dopo
disable_conflicts() {
  local pattern="$1"; shift
  local f
  for f in "$@"; do
    [ -f "$f" ] || continue
    if grep -qiE "$pattern" "$f" && ! grep -q "$MARK" "$f"; then
      echo "  scorciatoia Super+Spazio esistente in $f (verra' disattivata):"
      grep -niE "$pattern" "$f" | sed 's/^/    /'
      backup "$f"
      sed -i -E "/$pattern/I s/^/# [disattivata da handctl] /" "$f"
    fi
  done
}

case "$WM" in
  hyprland)
    HDIR="${XDG_CONFIG_HOME:-$HOME/.config}/hypr"
    command -v hyprctl >/dev/null && hyprctl version 2>/dev/null | head -1 | sed 's/^/  /'
    if [ -f "$HDIR/hyprland.lua" ]; then
      # ---- Hyprland >= 0.55: configurazione Lua
      CONF="$HDIR/hyprland.lua"
      grep -q "$MARK" "$CONF" && { echo "gia' installata in $CONF"; exit 0; }
      PAT='^[[:space:]]*hl\.bind\([[:space:]]*("SUPER[[:space:]]*\+[[:space:]]*space"|[A-Za-z_]+[[:space:]]*\.\.[[:space:]]*"[[:space:]]*\+[[:space:]]*space")'
      mapfile -t FILES < <(find "$HDIR" -name '*.lua' -not -name '*.bak*')
      for f in "${FILES[@]}"; do
        grep -qiE "$PAT" "$f" || continue
        echo "  scorciatoia Super+Spazio esistente in $f:"
        grep -niE "$PAT" "$f" | sed 's/^/    /'
        # si commenta solo se la bind sta tutta su una riga (parentesi bilanciate), altrimenti si
        # romperebbe la sintassi Lua
        if grep -iE "$PAT" "$f" | awk '{o=gsub(/\(/,"(");c=gsub(/\)/,")"); if(o!=c) bad=1} END{exit bad}'; then
          backup "$f"
          sed -i -E "/$PAT/I s/^/-- [disattivata da handctl] /" "$f"
          echo "    -> disattivata"
        else
          echo "    la bind occupa piu' righe: commentala a mano, poi rilancia questo script."
          exit 1
        fi
      done
      [ -f "$CONF.bak-handctl-$STAMP" ] || backup "$CONF"
      printf '\n-- %s\nhl.bind("SUPER + SPACE", hl.dsp.exec_cmd("%s"))\n' "$MARK" "$TOGGLE" >>"$CONF"
    elif [ -f "$HDIR/hyprland.conf" ]; then
      # ---- Hyprland <= 0.54: configurazione hyprlang
      CONF="$HDIR/hyprland.conf"
      grep -q "$MARK" "$CONF" && { echo "gia' installata in $CONF"; exit 0; }
      mapfile -t FILES < <(find "$HDIR" -name '*.conf' -not -name '*.bak*')
      disable_conflicts '^[[:space:]]*bind[a-z]*[[:space:]]*=[[:space:]]*(SUPER|\$mainMod|\$mod)[[:space:]]*,[[:space:]]*space[[:space:]]*,' "${FILES[@]}"
      [ -f "$CONF.bak-handctl-$STAMP" ] || backup "$CONF"
      printf '\n%s\nbind = SUPER, SPACE, exec, %s\n' "$MARK" "$TOGGLE" >>"$CONF"
    else
      echo "non trovo hyprland.lua ne' hyprland.conf in $HDIR. Contenuto della cartella:"
      ls -la "$HDIR" 2>&1 | sed 's/^/  /'
      exit 1
    fi
    echo "  aggiunta a $CONF"
    hyprctl reload >/dev/null 2>&1 && echo "Hyprland ricaricato." ;;
  sway|i3)
    CONF="$HOME/.config/$WM/config"
    [ -f "$CONF" ] || { echo "non trovo $CONF"; exit 1; }
    grep -q "$MARK" "$CONF" && { echo "gia' installata in $CONF"; exit 0; }
    FILES=("$CONF")
    [ -d "$HOME/.config/$WM/config.d" ] && mapfile -t -O 1 FILES < <(find "$HOME/.config/$WM/config.d" -type f -not -name '*.bak*')
    if grep -qE '^[[:space:]]*set[[:space:]]+\$mod[[:space:]]+Mod4' "$CONF"; then MODS='(Mod4|\$mod)'; else MODS='Mod4'; fi
    disable_conflicts "^[[:space:]]*bindsym[[:space:]]+(--[a-z-]+[[:space:]]+)*${MODS}\+space([[:space:]]|$)" "${FILES[@]}"
    [ -f "$CONF.bak-handctl-$STAMP" ] || backup "$CONF"
    EXTRA=""; [ "$WM" = i3 ] && EXTRA="--no-startup-id "
    printf '\n%s\nbindsym Mod4+space exec %s%s\n' "$MARK" "$EXTRA" "$TOGGLE" >>"$CONF"
    if [ "$WM" = sway ]; then swaymsg reload >/dev/null; else i3-msg reload >/dev/null; fi
    echo "$WM ricaricato." ;;
  niri)
    echo "niri: aggiungi a mano dentro il blocco binds { } di ~/.config/niri/config.kdl:"
    echo "    Mod+Space { spawn \"$TOGGLE\"; }"
    echo "(per il workspace 19 su niri: aggiungi una window-rule con match title=\"^handctl\$\")"
    exit 0 ;;
  *)
    echo "Desktop '$WM': crea una scorciatoia personalizzata Super+Spazio nelle impostazioni"
    echo "della tastiera con questo comando:"
    echo "    $TOGGLE"
    exit 0 ;;
esac
echo
echo "Fatto. Premi Super+Spazio per avviare handctl (finestra sul workspace 19), di nuovo per chiuderlo."
