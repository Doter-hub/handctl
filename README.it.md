# handctl: comandi con i gesti delle mani (Linux / Arch)

[English](README.md) · **Italiano**

Pipeline in tempo reale, tutta locale:

```
webcam ─► MediaPipe HandLandmarker ─► filtro One-Euro ─► feature invarianti ─► regole / MLP personale
          (21 punti 3D, ~10 ms CPU)     (anti-jitter)       (forma + orientaz.)    (con rifiuto "none")
                                                                                        │
                    azioni (shell / tasti) ◄─ arming opzionale ◄─ stabilizzatore temporale + swipe
```

## Installazione su Arch

```bash
sudo pacman -S python python-pip v4l-utils playerctl wireplumber libnotify
# per inviare tasti: python-evdev (consigliato, va anche su Wayland) oppure xdotool (X11) / wtype (Wayland)

cd handctl
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # mediapipe 0.10.35: funziona anche con Python 3.13/3.14
python -m handctl download-model         # scarica hand_landmarker.task in models/
python -m handctl run --dry-run          # finestra di anteprima, comandi solo stampati
```

`q` o `Esc` chiude la finestra. Togli `--dry-run` per eseguire davvero i comandi.

Per i tasti via evdev su Wayland (una volta sola):

```bash
echo 'KERNEL=="uinput", GROUP="input", MODE="0660"' | sudo tee /etc/udev/rules.d/99-uinput.rules
echo uinput | sudo tee /etc/modules-load.d/uinput.conf
sudo usermod -aG input $USER    # poi esci e rientra
```

## Avvio con Super+Spazio

```bash
./install-shortcut.sh        # rileva il window manager (Hyprland .lua o .conf, Sway, i3) e aggiunge la scorciatoia
```

- **Super+Spazio** avvia handctl e sposta la finestra di monitoraggio sul **workspace 19**.
  La finestra mostra il video della camera e, a fianco, lo stato e la lista dei comandi dati.
- **Super+Spazio di nuovo** lo chiude (come `q` nella finestra).
- Un'eventuale scorciatoia Super+Spazio già presente viene commentata, con backup `*.bak-handctl-*`.
- Log: `$XDG_RUNTIME_DIR/handctl.log`. Workspace diverso: `HANDCTL_WORKSPACE=5`.
  Modalità prova: `HANDCTL_ARGS="--dry-run"`. Entrambe vanno impostate nel comando della scorciatoia.

## Gesti

**Tutte le combinazioni di dita.** Il riconoscitore a regole distingue quale dito è alzato
(pollice, indice, medio, anulare, mignolo: 32 combinazioni per mano), il numero di dita alzate
(`dita_0` … `dita_5`) e la mano (`destra:` / `sinistra:`). `python -m handctl gesti` stampa
l'elenco completo; nella finestra cinque caselle mostrano in tempo reale quali dita vede.
Alcune combinazioni sono difficili da fare per la mano (es. anulare da solo): se un dito è a
metà il risultato è "nessun gesto".

**Nomi classici:** `open_palm`, `fist`, `point`, `peace`, `three`,
`rock`, `ok`, `pinch`, `thumbs_up`, `thumbs_down`, più gli swipe `swipe_left/right/up/down`
(a mano aperta). Le regole hanno uno stato "incerto" per ogni dito: se un dito è a metà
il risultato è `none` e non parte nessun comando.

**Personali (consigliato per la massima precisione):**

```bash
python -m handctl collect fist -s 20        # muovi la mano: distanze, angoli, entrambe le mani
python -m handctl collect peace -s 20
python -m handctl collect none -s 60        # IMPORTANTE: mani "a caso", gesticolare, digitare, toccarsi il viso
python -m handctl train                     # stampa la matrice di confusione su dati mai visti
python -m handctl run                       # con recognition.mode: auto usa il modello se presente
```

Puoi registrare gesti nuovi con qualsiasi nome e collegarli in `config.yaml`.

## Mappa dei gesti

`python -m handctl comandi` stampa la mappa completa. I comandi importanti sono tutti sulla
mano **destra**:

| Destra | Azione (browser / altre app) | Nel terminale (kitty) |
|---|---|---|
| indice | copia (Ctrl+C) | Ctrl+Shift+C |
| indice + medio | incolla (Ctrl+V) | Ctrl+Shift+V |
| 3 dita | screenshot (grimblast) | uguale |
| pollice + mignolo | apri terminale (kitty) | uguale |
| indice + mignolo | chiudi finestra | uguale |
| pollice giù | interrompi (Esc) | Ctrl+C |
| pollice su | conferma (Invio) | uguale |
| pugno | play/pausa | uguale |
| mano aperta, swipe ← / → | scheda prec./succ. (Ctrl+Tab) | Ctrl+Shift+← / → |

Sinistra: indice = conferma, indice + medio = annulla, pollice + mignolo = muto.
Due pugni tenuti 1 secondo = spegni handctl (come Super+Spazio).
Modalità (sinistra tenuta + destra): pugno sinistro = media (volume, muto, play, tracce);
sinistra aperta = finestre (chiudi/nuova scheda, apri browser, schermo intero, flottante, workspace).

## Focus con lo sguardo (Hyprland)

La finestra che **guardi** prende il focus, così i gesti agiscono lì (copia nel terminale se
guardi il terminale, nel browser se guardi il browser).

```bash
python -m handctl download-model      # scarica anche il modello del volto (una volta)
python -m handctl calibra-sguardo     # ~45 s: 2 giri da 9 punti, guarda in modo naturale
python -m handctl prova-sguardo       # verifica la calibrazione attuale (4 riquadri)
```

- **Accendi/spegni**: pollice + mignolo con **entrambe** le mani, tenuti 1 secondo
  (oppure `run --sguardo`). Nella finestra: "SGUARDO: ON" e la mini-mappa con il punto guardato.
- La finestra prende il focus quando la guardi per la maggior parte di mezzo secondo
  (`gaze.dwell_ms`, `gaze.ratio`): le occhiate veloci e i battiti di ciglia non spostano niente.
- Un comando dato con i gesti va sempre alla finestra che stai guardando in quel momento.
- Usa iridi, direzione degli occhi stimata da MediaPipe (blendshapes) e rotazione della testa:
  in calibrazione guarda in modo naturale, anche muovendo la testa.
- Precisione: con una webcam l'errore è di qualche centimetro. Va benissimo per scegliere tra
  2–4 finestre affiancate; rifai la calibrazione se cambi molto posizione o luce.

## Modalità, profili, attivazione

- **Gesto di attivazione** (`arming`): tieni ferma una mano aperta per mezzo secondo e i comandi
  si attivano; restano attivi finché usi i gesti e si spengono dopo 10 s di pausa
  (nella finestra: ATTIVO 7s / IN PAUSA). `wake_gesture: null` lo disattiva.
- **Modalità** (`modes`): la mano sinistra tenuta in una posa sceglie lo strato, la destra fa
  l'azione. Pugno sinistro = media (volume, muto, tracce), mano sinistra aperta = finestre
  (chiudi, schermo intero, flottante, sposta). Ogni modalità diventa una serie di combinazioni
  `"sinistra:fist & destra:..."`.
- **Profili** (`profiles`): binding diversi a seconda della finestra attiva (classe letta con
  hyprctl / swaymsg / xdotool). Nel terminale copia/incolla diventano Ctrl+Shift+C/V e annulla
  è Ctrl+C.
- **Alternative** con `|` (`"sinistra:indice | sinistra:elle"`) e combinazioni con `&`.
- Un gesto che fa parte di una combinazione o modalità scatta quando lo **abbassi**
  (`combo_mode: release`), così l'ordine in cui alzi le mani non conta.

## Configurazione

Tutto è in `config.yaml`: camera, soglie, tempi di tenuta (`hold_ms`), swipe e la sezione
`bindings` (gesto → `shell` / `keys`, `repeat`, `cooldown_ms`).
`arming.wake_gesture` attiva una modalità in cui i comandi funzionano solo per qualche secondo
dopo un gesto di attivazione: elimina quasi del tutto i comandi involontari.

## Misure

```bash
python -m handctl bench          # FPS, tempo di inferenza, latenza camera -> risultato
python tests/test_all.py         # test senza camera (mani sintetiche + landmark reali MediaPipe)
```

## AI locale (opzionale)

`vlm.enabled: true` collega un modello visione-linguaggio locale (server OpenAI-compatibile, per
esempio `llama-server` di llama.cpp oppure Ollama) come **secondo parere** per i binding con
`verify_vlm: true`. È lento (centinaia di ms o più), quindi non sta nel loop in tempo reale.
Nota: MiniCPM5-1B è un modello **solo testo**; per le immagini serve un modello della serie
MiniCPM-V (per esempio la 4.6).

## Struttura

| file | ruolo |
|---|---|
| `handctl/tracker.py` | camera a bassa latenza (thread, ultimo frame), MediaPipe, One-Euro |
| `handctl/features.py` | normalizzazione (traslazione, scala, rotazione, specchio sinistra/destra), angoli delle articolazioni |
| `handctl/rules.py` | riconoscitore a regole, orientato alla precisione |
| `handctl/classifier.py` | MLP NumPy + rifiuto open-set (probabilità + distanza dalla classe) |
| `handctl/temporal.py` | stabilizzatore (voto a maggioranza + isteresi), swipe, arming |
| `handctl/engine.py` | collega tutto; testabile senza camera |
| `handctl/actions.py` | shell e tasti (evdev / xdotool / wtype / ydotool) |
| `handctl/vlm.py` | verifica opzionale con VLM locale |

I file in `tests/fixtures/` sono landmark di test ufficiali di MediaPipe (Apache 2.0).
