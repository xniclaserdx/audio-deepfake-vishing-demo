# Audio Deepfake Vishing Demo

A small Flask web app for a "real or fake" listening game. The app plays an
audio sample, lets the user guess whether it is authentic or synthetic, and then
reveals the stored detector prediction and fake probability.

This repository also includes the core training and inference scripts plus a
pretrained classifier checkpoint. It also includes the denoising robustness
experiment used to test whether speech enhancement helps under noisy conditions.
Raw audio datasets and generated experiment results are intentionally not
included.

## What Is Included

- `game_app.py` - Flask backend for rounds, reveal logic, and audio streaming.
- `templates/game.html` - Web UI.
- `static/game.css` and `static/game.js` - Styling and frontend behavior.
- `train.py` - Wav2Vec2-based training and evaluation pipeline.
- `predict.py` - Segment-level inference for a WAV file.
- `prepare_data.py` - Helper for building a local `data/real` and `data/fake` layout.
- `denoising_experiment.py` - Fixed-checkpoint noise and denoising evaluation.
- `models/best_classifier.pt` - Pretrained classifier checkpoint.
- `requirements.txt` and `requirements-torch-*.txt` - Runtime and PyTorch dependencies.
- `LICENSE` - MIT license.

## What Is Not Included

- Audio datasets or WAV files.
- Generated figures, prediction CSVs, metrics JSON files, and local run outputs.
- Threshold/SNR sweep artifacts or exploratory embedding images.
- Hugging Face caches, virtual environments, or local environment files.

Generated training outputs are written under `results/` by default. That folder
is ignored by Git.

## Setup

Create a virtual environment:

```powershell
python -m venv .venv
```

Install PyTorch for GPU:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-torch-gpu.txt
```

CPU fallback:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-torch-cpu.txt
```

Then install the remaining dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Download Data

The training pipeline needs one folder with authentic speech and one folder with
synthetic speech. The setup used for this project is:

- Real speech: [M-AILABS German corpus](https://github.com/coqui-ai/open-speech-corpora), usually distributed as `de_DE.tgz`.
- Fake speech: [mueller91/MLAAD](https://huggingface.co/datasets/mueller91/MLAAD), German subset under `fake/de/`.

Check the dataset pages and licenses before using or redistributing data. MLAAD
is provided for non-commercial academic research use, and raw audio is not
included in this repository.

Create local download folders:

```powershell
New-Item -ItemType Directory -Force -Path downloads\m-ailabs
New-Item -ItemType Directory -Force -Path downloads\MLAAD
```

Download and unpack M-AILABS German real speech:

```powershell
curl.exe -L --retry 10 -C - `
  -o downloads\m-ailabs\de_DE.tgz `
  https://ics.tau-ceti.space/data/Training/stt_tts/de_DE.tgz

tar.exe -xzf downloads\m-ailabs\de_DE.tgz -C downloads\m-ailabs
```

Download the German fake subset of MLAAD from Hugging Face:

```powershell
.\.venv\Scripts\hf.exe auth login

@'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="mueller91/MLAAD",
    repo_type="dataset",
    allow_patterns=["fake/de/**"],
    local_dir="downloads/MLAAD",
)
'@ | .\.venv\Scripts\python.exe -
```

Build the training layout:

```powershell
.\.venv\Scripts\python.exe prepare_data.py `
  --real-root downloads\m-ailabs `
  --fake-root downloads\MLAAD\fake\de `
  --output data `
  --mode hardlink
```

If hardlinking fails because the source and output folders are on different
drives, rerun the command with `--mode copy`.

## Use The Included Model

Run inference on one WAV file:

```powershell
.\.venv\Scripts\python.exe predict.py path\to\audio.wav --checkpoint models\best_classifier.pt
```

The script prints segment-level fake probabilities and can optionally write JSON:

```powershell
.\.venv\Scripts\python.exe predict.py path\to\audio.wav --output results\prediction.json
```

## Train Your Own Model

Training expects local WAV files in this layout:

```text
data/
  real/
    *.wav
  fake/
    *.wav
```

You can build that layout from two source folders:

```powershell
.\.venv\Scripts\python.exe prepare_data.py `
  --real-root path\to\real_wavs `
  --fake-root path\to\fake_wavs `
  --output data
```

Then train:

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data
```

By default, the best checkpoint is written to `models/best_classifier.pt`, while
metrics and plots are written to `results/`.

## Denoising Robustness Experiment

The denoising experiment keeps the detector checkpoint fixed and compares four
conditions:

```text
clean -> detector
noise -> detector
noise -> denoiser -> detector
clean -> denoiser -> detector
```

Run it with:

```powershell
.\.venv\Scripts\python.exe denoising_experiment.py `
  --data-dir data `
  --checkpoint models\best_classifier.pt `
  --experiment-dir results\denoising
```

The default denoiser model is `dns64`. Generated WAV exports, metrics, plots,
prediction CSVs, and LaTeX snippets are written below `results/denoising/` and
are ignored by Git.

## Run The Web Demo

The Flask app expects local audio files and matching prediction CSVs. These are
kept out of GitHub because audio datasets can be large and may have separate
license conditions.

Expected local demo layout:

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
  test_clean_denoised/
    real/
      *.wav
    fake/
      *.wav

demo_predictions/
  predictions_clean.csv
  predictions_noise.csv
  predictions_noise_denoised.csv
  predictions_clean_denoised.csv
```

Each prediction CSV must have the columns:

```text
label,label_name,fake_probability,prediction,prediction_name
```

Rows must be in the same sorted order as the WAV files inside the corresponding
condition folder.

Start the app:

```powershell
.\.venv\Scripts\python.exe game_app.py
```

Or pass explicit folders:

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

After running the denoising experiment, the demo can be pointed at its local
outputs:

```powershell
.\.venv\Scripts\python.exe game_app.py `
  --data-root results\denoising\data `
  --predictions-dir results\denoising\visualizations
```
