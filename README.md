# Erkennung KI-generierter Sprache als Abwehr gegen Vishing-Angriffe

Dieses Projekt gehört zur Hausarbeit **„Erkennung KI-generierter Sprache als
Abwehr gegen Vishing-Angriffe im Social Engineering“**. Es implementiert eine
nachvollziehbare Pipeline zur Erkennung deutscher Audio-Deepfakes mit
selbstüberwachten Sprachrepräsentationen.

Der Kernansatz:

- Audiodaten werden auf Mono, 16 kHz und drei Sekunden Segmentlänge vereinheitlicht.
- Ein vortrainiertes wav2vec-2.0-Modell extrahiert Sprachrepräsentationen.
- Ein kompakter PyTorch-Klassifikator unterscheidet zwischen authentischer und synthetischer Sprache.
- Die Evaluation umfasst saubere Testdaten und verrauschte Varianten.

## Abgabeinhalt

Das Repository enthält Quellcode, Dokumentation und kleine Ergebnisartefakte
unter `results/`. Nicht enthalten sind Rohdaten, virtuelle Umgebungen,
Hugging-Face-Caches oder große Audiodateien.

Wichtige Dateien:

- `train.py`: Training, Evaluation, Checkpointing und Visualisierungen.
- `predict.py`: Segmentweise Inferenz für längere Audioaufnahmen.
- `prepare_data.py`: Aufbau der erwarteten `data/real`- und `data/fake`-Struktur.
- `download_mlaad.py`: Hilfsskript zum Download des deutschen MLAAD-Anteils.
- `denoising_experiment.py`, `sweep_experiments.py`, `embedding_visualization.py`: Zusatzexperimente zur Robustheit und Analyse.
- `game_app.py`: Optionale interaktive Demo-App.
- `SUBMISSION.md`: Kurzanleitung speziell für die Abgabe.

## Setup

Python 3.12 wurde für die vorhandenen Ergebnisse verwendet.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

GPU-Setup mit CUDA-12.8-PyTorch:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-torch-gpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

CPU-Fallback:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-torch-cpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Falls `python` auf den Systeminterpreter zeigt, die Skripte explizit mit
`.\.venv\Scripts\python.exe` starten.

## Datenstruktur

Das Training erwartet lokal vorbereitete WAV-Dateien in dieser Struktur:

```text
data/
  real/
    *.wav
  fake/
    *.wav
```

Für die Arbeit wurden deutscher authentischer Sprachanteil aus M-AILABS und
deutscher synthetischer Sprachanteil aus MLAAD verwendet. Die Rohdaten werden
wegen Größe und Lizenzbedingungen nicht mitgeliefert. Details stehen in
[`DATA.md`](DATA.md).

## Training

Standardlauf:

```powershell
python train.py --data-dir data --epochs 10 --batch-size 8
```

Mit expliziten Ausgabepfaden:

```powershell
python train.py `
  --data-dir data `
  --epochs 10 `
  --batch-size 8 `
  --output results\main\best_classifier.pt `
  --metrics-output results\main\test_metrics.json `
  --visuals-dir results\main\visualizations
```

Der Standard-Feature-Extractor ist `facebook/wav2vec2-base`. Für die XLSR-Variante:

```powershell
python train.py --data-dir data --model-name facebook/wav2vec2-large-xlsr-53
```

## Inferenz

Segmentweise Bewertung einer längeren WAV-Datei:

```powershell
python predict.py path\to\call.wav --checkpoint results\main\best_classifier.pt --hop-seconds 1.5
```

Die Ausgabe enthält pro Segment die Fake-Wahrscheinlichkeit, einen laufenden Score
und ein Flag anhand des Schwellwerts.

## Vorhandene Ergebnisse

Die in der Arbeit verwendeten Ergebnisdateien wurden nicht neu berechnet, sondern
aus der bestehenden Experimentumgebung übernommen.

Hauptergebnis aus `results/main/test_metrics.json`:

| Variante | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 0.888 | 0.899 | 0.875 | 0.886 | 0.960 |
| noise | 0.506 | 0.503 | 0.928 | 0.653 | 0.573 |

Weitere Artefakte:

- `results/main/visualizations/`: Trainingskurven, Konfusionsmatrizen, ROC/PR-Kurven und Score-Verteilungen.
- `results/denoising/`: Denoising-Robustheit und zugehörige Visualisierungen.
- `results/sweeps/`: Threshold- und SNR-Sweeps.
- `results/embeddings/`: PCA-Visualisierung der Embeddings.

## Optionale Demo-App

Die Oberfläche der Demo-App liegt in `templates/game.html`, `static/game.css` und
`static/game.js`. Die Abgabe enthält keine Demo-Audiodaten. Falls die exportierten
Denoising-Test-WAVs lokal vorhanden sind:

```powershell
python game_app.py --data-root path\to\denoising\data --predictions-dir results\denoising\visualizations
```

Dann im Browser öffnen:

```text
http://127.0.0.1:5000
```

## Packaging

Die saubere Abgabe-Zip wird mit folgendem Befehl erstellt:

```powershell
.\make_submission.ps1
```

Falls Windows die Ausführung lokaler Skripte blockiert:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\make_submission.ps1
```

Ziel:

```text
dist/Niclas_Erdmann_Deepfake_Trainer_Abgabe_2026-06-29.zip
```

Die Zip schließt `.venv`, `.git`, `data/`, Caches, Roh-Audiodateien und temporäre
Build-Dateien aus.
