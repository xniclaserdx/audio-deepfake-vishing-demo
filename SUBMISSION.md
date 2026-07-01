# Hinweise zur Abgabe

## Projekt

**Erkennung KI-generierter Sprache als Abwehr gegen Vishing-Angriffe im Social Engineering**

Dieses Archiv enthält den Quellcode, die Dokumentation und die vorhandenen
Ergebnisartefakte zur Audio-Deepfake-Erkennung. Die Ergebnisse wurden für die
Zip-Erstellung nicht neu berechnet.

## Inhalt der Zip

Enthalten:

- Python-Skripte für Datenaufbereitung, Training, Inferenz und Zusatzexperimente.
- `README.md`, `DATA.md` und `SUMMARY.md`.
- `results/main/` mit Checkpoint, Metriken und Visualisierungen.
- `results/denoising/`, `results/sweeps/`, `results/embeddings/` mit kleinen Ergebnisartefakten.
- `templates/` und `static/` für die optionale Demo-App.

Nicht enthalten:

- Rohdaten (`data/`).
- Virtuelle Umgebung (`.venv/`).
- Git-Verzeichnis (`.git/`).
- Hugging-Face- oder Python-Caches.
- Große Audioformate wie WAV, MP3, FLAC oder M4A.

## Schnellstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements-torch-cpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Für ein CUDA-12.8-GPU-System stattdessen:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-torch-gpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Vorhandene Hauptergebnisse

Datei: `results/main/test_metrics.json`

| Variante | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 0.888 | 0.899 | 0.875 | 0.886 | 0.960 |
| noise | 0.506 | 0.503 | 0.928 | 0.653 | 0.573 |

Checkpoint:

```text
results/main/best_classifier.pt
```

## Reproduktion

Die Rohdaten müssen separat bezogen werden, siehe `DATA.md`. Danach:

```powershell
python prepare_data.py `
  --real-root path\to\m-ailabs\de_DE `
  --fake-root path\to\MLAAD_fake_de `
  --output data `
  --limit-per-class 5000
```

Training:

```powershell
python train.py `
  --data-dir data `
  --epochs 10 `
  --batch-size 8 `
  --output results\main\best_classifier.pt `
  --metrics-output results\main\test_metrics.json `
  --visuals-dir results\main\visualizations
```

Segment-Inferenz:

```powershell
python predict.py path\to\audio.wav --checkpoint results\main\best_classifier.pt
```

## Optionale Demo-App

Die Oberfläche der Demo-App ist in der Abgabe enthalten. Die dafür nötigen
Audio-Samples sind nicht enthalten.

Wenn lokal exportierte Denoising-Testdaten vorhanden sind:

```powershell
python game_app.py --data-root path\to\denoising\data --predictions-dir results\denoising\visualizations
```

Browser:

```text
http://127.0.0.1:5000
```

## Technische Hinweise

- Python 3.12 wurde für die vorhandene Umgebung verwendet.
- Der erste Lauf lädt externe Modelle wie `facebook/wav2vec2-base` über Hugging Face.
- MP3-Robustheit ist optional und hängt vom lokalen Torchaudio/FFmpeg-Backend ab.
- Reproduzierbarkeit setzt dieselbe Datenbasis und dieselben Splits/Seeds voraus.
- Falls Windows `.ps1`-Dateien blockiert, kann die Zip-Erstellung mit
  `powershell -NoProfile -ExecutionPolicy Bypass -File .\make_submission.ps1`
  gestartet werden.
