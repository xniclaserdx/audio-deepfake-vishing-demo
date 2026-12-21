# Audio Deepfake Vishing Demo

This repository contains a reproducible German audio-deepfake detector and a
small Flask listening game. The included checkpoint combines a frozen
`facebook/wav2vec2-base` encoder with a binary classifier trained to separate
real and synthetic speech.

The raw audio is deliberately not stored in GitHub. It is large and has its own
licensing conditions. Instead, the project downloads it directly from its
original sources on the machine that runs the demo.

## One-Command Demo (Windows)

Requirements: Windows, Python 3.10 or newer, internet access, and about 40 GB of free
storage. An NVIDIA GPU is recommended but not required.

Clone the repository, open PowerShell in the repository folder, then run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -DownloadData
```

On the first run the script will:

1. Create `.venv` and install the matching PyTorch runtime (GPU automatically
   when NVIDIA is available, otherwise CPU).
2. Download and cache `facebook/wav2vec2-base`.
3. Download the source datasets, stage 5,000 real and 5,000 fake WAV files, and
   create a small local listening-game subset.
4. Open the game at `http://127.0.0.1:5000`.

The MLAAD download requires a free Hugging Face login. The script opens the
normal login prompt on the first run. All later starts are simply:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1
```

The data transfer is sizeable: M-AILABS German speech is about 20 GB and the
MLAAD German synthetic subset is about 10 GB. Both download paths resume after
an interruption. The listening game itself uses only 8 samples per class and
stores those local files in ignored folders.

Use CPU explicitly when no GPU should be used:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Device Cpu
```

## Included Files

- `models/best_classifier.pt`: pretrained binary classifier checkpoint.
- `train.py`: frozen-Wav2Vec2 training, evaluation, and paper-ready plots.
- `predict.py`: segment-level inference for a single WAV file.
- `denoising_experiment.py`: fixed-checkpoint 10 dB noise and DNS64 denoising experiment.
- `prepare_data.py`: creates the required `data/real` and `data/fake` layout.
- `build_demo.py`: selects local examples and creates matching game predictions.
- `setup.ps1`, `download_data.ps1`, and `run_demo.ps1`: the Windows setup and demo path.

Raw WAV files, cached models, local data, visualizations, prediction CSVs, and
research results are ignored by Git.

## Data Sources

The reproducible setup uses the following data sources:

- Real German speech: [M-AILABS](https://github.com/i-celeste-aurora/m-ailabs-dataset)
  (`de_DE.tgz`).
- Synthetic German speech: [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD)
  (`fake/de/`).

The automatic downloader stages 5,000 WAV files per class with a fixed seed.
It does not upload, redistribute, or commit raw audio. Review and comply with
each source's license and access terms before use; MLAAD is intended for
non-commercial academic research.

## Manual Setup and Use

The one-command path above is the recommended route. For individual commands:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
powershell -ExecutionPolicy Bypass -File .\download_data.ps1
```

Run the supplied detector on a WAV file:

```powershell
.\.venv\Scripts\python.exe predict.py path\to\audio.wav --checkpoint models\best_classifier.pt
```

Train a new classifier after the data layout is ready:

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data
```

Run the denoising robustness experiment with the included checkpoint:

```powershell
.\.venv\Scripts\python.exe denoising_experiment.py `
  --data-dir data `
  --checkpoint models\best_classifier.pt `
  --experiment-dir results\denoising
```

The denoising script uses `dns64` by default and writes its WAV exports,
metrics, prediction CSVs, and figures under `results/denoising/`. To launch the
game with those four conditions, use:

```powershell
.\.venv\Scripts\python.exe game_app.py `
  --data-root results\denoising\data `
  --predictions-dir results\denoising\visualizations
```

## License

The project code is available under the [MIT License](LICENSE). Dataset licenses
and terms remain with their respective providers.

## Listening game tests

Run these checks from the repository root with Flask installed and Node.js 20+
available. The Python tests generate temporary WAV files. The JavaScript tests
simulate delayed and failed requests using Node's built-in test runner.

```powershell
python -m unittest discover -s tests
node --test tests/game.test.js
```

The game assigns random sample IDs at startup. Reload the page after restarting
the server. New demo CSVs include a filename column that the game checks against
the sorted WAV files. Older CSVs still rely on row order within each label.
