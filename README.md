# Audio Deepfake Vishing Demo

A small Flask web app for a "real or fake" listening game. The app plays an
audio sample, lets the user guess whether it is authentic or synthetic, and then
reveals the stored detector prediction and fake probability.

This public repository intentionally contains only the demo app. It does not
include training code, raw datasets, generated audio, private experiment logs,
or local experiment material.

## What Is Included

- `game_app.py` - Flask backend for rounds, reveal logic, and audio streaming.
- `templates/game.html` - Web UI.
- `static/game.css` and `static/game.js` - Styling and frontend behavior.
- `requirements.txt` - Minimal runtime dependency list.
- `LICENSE` - MIT license.

## What Is Not Included

- Audio datasets or WAV files.
- Training scripts and checkpoints.
- Generated figures, CSV exports, and local environment files.

The demo expects local audio files and matching prediction CSVs. These are kept
out of GitHub because audio datasets can be large and may have separate license
conditions.

## Expected Local Data Layout

The default folders are `demo_data/` and `demo_predictions/`, but you can pass
custom paths when starting the app.

```text
demo_data/
  test_clean/
    real/
      *.wav
    fake/
      *.wav
  test_noise/
    real/
      *.wav
    fake/
      *.wav
  test_noise_denoised/
    real/
      *.wav
    fake/
      *.wav

demo_predictions/
  predictions_clean.csv
  predictions_noise.csv
  predictions_noise_denoised.csv
```

Each prediction CSV must have the columns:

```text
label,label_name,fake_probability,prediction,prediction_name
```

Rows must be in the same sorted order as the WAV files inside the corresponding
condition folder.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Using the default local folders:

```powershell
.\.venv\Scripts\python.exe game_app.py
```

Using explicit folders:

```powershell
.\.venv\Scripts\python.exe game_app.py `
  --data-root path\to\demo_data `
  --predictions-dir path\to\demo_predictions
```

Open:

```text
http://127.0.0.1:5000
```

If no local samples are configured, the app still starts and shows a setup
message instead of failing.
