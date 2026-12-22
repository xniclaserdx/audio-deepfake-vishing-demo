# German audio deepfake detection

Can you tell a real voice from a synthetic one after three seconds of German speech?

This listening game explores a challenge in voice phishing (vishing) prevention.
Listen to a clean or noisy clip, decide whether the voice is synthetic, then
compare your answer with the recording's label and a PyTorch classifier's prediction.

<img src="docs/listening-game.png" width="720" alt="The German listening game with a clean clip selected, Real and Fake buttons, and separate scores for the listener and model">

## How it works

[Training](train.py) converts each recording to 16 kHz mono and takes the first
three seconds, padding short clips with silence. A frozen Wav2Vec2 encoder produces
a sequence of features. Averaging over time gives the classifier 768 values per clip.
Only the classifier's **213,377 parameters** are trained, so the encoder can be
reused without fine-tuning it on the German speech data.

The [Flask app](game_app.py) serves clips and [precomputed predictions](build_demo.py),
so each round runs without loading the model. The [denoising experiment](denoising_experiment.py)
uses the same classifier on four versions of each clip to isolate the effect of
adding noise and applying a speech denoiser.

## Try one WAV file

Use PowerShell on Windows with Python 3.11–3.13 and the `py` launcher. From the
repository root, replace `sample.wav` with a local recording. This downloads
the dependencies and `facebook/wav2vec2-base`. The [classifier](models/best_classifier.pt)
is included, so you can skip the speech datasets.

```powershell
$env:HF_HOME = "$env:LOCALAPPDATA\AudioDeepfakeVishingDemo\huggingface"
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Device Cpu
.\.venv\Scripts\python.exe predict.py .\sample.wav
```

[Prediction](predict.py) processes the whole file in three-second segments.
The JSON shows each segment's score and the mean of up to three recent scores.
The file is flagged if that running mean ever reaches 0.5. A high score suggests
synthetic speech. It cannot establish a caller's identity or intent.

## Play the listening game

For a small demo, place at least eight WAV files each in `data/real/` and
`data/fake/`. Run the following command and open [localhost:5000](http://127.0.0.1:5000).

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1
```

The first run creates clean and noisy versions of eight clips per class.
Use `-RebuildDemo` after changing the recordings. The launcher can also set up
a fresh clone and download the German datasets in one step.

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -DownloadData
```

Allow roughly 30 GB for downloads plus space for extraction and model files.
The downloader stages up to 5,000 files per class from [M-AILABS](https://github.com/i-celeste-aurora/m-ailabs-dataset)
and [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD). MLAAD requires
Hugging Face access and is intended for non-commercial academic research.
Review each dataset's terms before use.

## Train and evaluate

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data
.\.venv\Scripts\python.exe denoising_experiment.py --checkpoint results\best_classifier.pt --force
```

Training selects the checkpoint with the best validation F1 and saves it in
`results/` alongside test metrics and plots. The optional MP3 test uses FFmpeg
with `libmp3lame`. The second command compares clean clips and clips with added
noise (10 dB signal-to-noise ratio), each with and without DNS64 denoising.
`--force` regenerates the audio to avoid reusing earlier experiment settings.

To hear all four conditions in the game, run the following command.

```powershell
.\.venv\Scripts\python.exe game_app.py `
  --data-root results\denoising\data `
  --predictions-dir results\denoising\visualizations
```

### What the scores mean

The split reserves about 15% of each class for validation and 15% for testing.
The remaining 70% goes into training. Speakers and synthesis systems can appear
in more than one split. Each class in the default setup comes from a different
dataset, so the model may also pick up differences in recording conditions.
Testing on unseen speakers and generators would better measure how well it
generalizes to new calls.

## Tests

Run from the repository root after setup. The JavaScript tests use Node.js 20+.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
node --test tests/game.test.js
```

The code is available under the [MIT License](LICENSE). Audio stays local.
