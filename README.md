# handctl

**Control your Linux desktop with hand gestures, using just a webcam.** Everything runs locally: no cloud, no video leaves your machine.

**English** · [Italiano](README.it.md)

<!-- demo: docs/demo.gif -->

## What it does

- **Recognises hands in real time**: 32 finger combinations per hand, classic gestures (fist, peace, thumbs up...) and swipes.
- **Runs any action**: key presses or shell commands, all defined in one YAML file.
- **Adapts to the active window**: "copy" sends Ctrl+C in the browser and Ctrl+Shift+C in the terminal.
- **Two-hand modes**: hold a pose with the left hand to change what the right hand does (media, windows...).
- **Avoids accidental commands**: an open palm arms the gestures, and half-raised fingers count as "no gesture".
- **Focus by gaze (experimental, Hyprland only)**: the window you look at gets the focus. A webcam can tell apart a few areas of the screen, not exact points.

## Default gestures

Hold an open hand still for half a second to activate the commands, then use your **right hand**:

| Gesture | Action | In the terminal |
|---|---|---|
| ☝️ Index | Copy | Ctrl+Shift+C |
| ✌️ Index + middle | Paste | Ctrl+Shift+V |
| Three fingers | Screenshot | same |
| 🤙 Thumb + pinky | Open terminal | same |
| 🤘 Index + pinky | Close window | same |
| 👍 Thumb up | Enter | same |
| 👎 Thumb down | Esc | Ctrl+C |
| ✊ Fist | Play / pause | same |
| 🖐️ Open hand, swipe ← → | Previous / next tab | Ctrl+Shift+← / → |

Hold **both fists** for one second to quit. `python -m handctl comandi` prints the full map.

## Install

Developed on Arch Linux with Hyprland. Key presses also support X11 and other Wayland compositors, but those are less tested.

```bash
sudo pacman -S python python-pip v4l-utils playerctl wireplumber libnotify
git clone https://github.com/Doter-hub/handctl.git
cd handctl
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m handctl download-model
```

Try it safely first. This opens the preview and only prints the commands:

```bash
python -m handctl run --dry-run
```

Remove `--dry-run` to run them for real. Press `q` or `Esc` to close the window.

<details>
<summary><b>Allow virtual key presses on Wayland (once)</b></summary>

```bash
echo 'KERNEL=="uinput", GROUP="input", MODE="0660"' | sudo tee /etc/udev/rules.d/99-uinput.rules
echo uinput | sudo tee /etc/modules-load.d/uinput.conf
sudo usermod -aG input $USER    # then reboot
```

Members of the `input` group can read all input devices, so only add users you trust.
</details>

<details>
<summary><b>Start and stop with Super+Space</b></summary>

```bash
./install-shortcut.sh    # Hyprland, Sway or i3; backs up your config first
```
</details>

## Configure

Bindings live in [`config.yaml`](config.yaml):

```yaml
bindings:
  "destra:peace": {label: "paste", keys: "ctrl+v", hold_ms: 300}
  "destra:fist":  {label: "play/pause", shell: "playerctl play-pause"}
```

`destra:` is the right hand and `sinistra:` the left. Names, labels and command output are in Italian for now; `python -m handctl gesti` lists every gesture. The defaults use `kitty`, `grimblast`, `playerctl` and Hyprland commands, so change them to match your setup.

## How it works

```
webcam → MediaPipe hand landmarks → One-Euro filter → finger-state rules → temporal voting → action
         (21 3D points per hand)     (less jitter)     (or your own MLP)    (stable gestures)
```

You can also record your own gestures and train a small personal model with `collect` and `train`. The [Italian README](README.it.md) covers this, gaze calibration and the code structure in detail.

## Tests

No camera needed:

```bash
python tests/test_all.py
```

## License

[MIT](LICENSE). The landmark files in `tests/fixtures/` come from MediaPipe (Apache 2.0).
