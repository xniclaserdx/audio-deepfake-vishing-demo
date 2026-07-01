# Zusammenfassung zur Abgabe

## Titel

Erkennung KI-generierter Sprache als Abwehr gegen Vishing-Angriffe im Social Engineering

## Kurzbeschreibung

Im Projekt wurde ein System zur automatischen Unterscheidung zwischen authentischer
und synthetischer deutscher Sprache umgesetzt. Der Ansatz kombiniert ein
vortrainiertes Sprachmodell zur Merkmalsextraktion mit einem kompakten
Klassifikator und bewertet die Robustheit unter praxisnahen Störbedingungen.

## Zielsetzung

1. Aufbau einer reproduzierbaren Pipeline zur Erkennung deutschsprachiger Audio-Deepfakes.
2. Quantitative Bewertung auf sauberen und verrauschten Audiodaten.
3. Segmentbasierte Vorhersage für längere Audioaufnahmen.
4. Optionale interaktive Demonstration des Klassifikators.

## Datengrundlage

- Synthetische Sprache: MLAAD, deutscher Anteil.
- Authentische Sprache: M-AILABS, deutscher Anteil.
- Vereinheitlichung: Mono, 16 kHz, Segmentlänge drei Sekunden.

Verwendete Trainingsstruktur:

```text
data/
  real/
  fake/
```

Die Rohdaten sind wegen Größe und Lizenzbedingungen nicht in der Abgabe-Zip
enthalten. Die Beschaffung und Aufbereitung sind in `DATA.md` dokumentiert.

## Methodik

Als Frontend wird wav2vec 2.0 eingesetzt, standardmäßig
`facebook/wav2vec2-base`. Auf den extrahierten Embeddings wird ein
leichtgewichtiges neuronales Klassifikationsmodell trainiert.

Training und Evaluation:

- Klassenbalancierung auf die kleinere Klasse.
- Stratified Train/Validation/Test Split.
- Modellauswahl über Validierungs-F1.
- Early Stopping zur Reduktion von Overfitting.
- Evaluation auf `clean` und `noise`; MP3 ist optional abhängig vom lokalen Audio-Backend.

## Hauptergebnisse

Die folgenden Werte stammen aus den vorhandenen Ergebnisartefakten und wurden für
die Abgabe nicht neu berechnet.

| Variante | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 0.888 | 0.899 | 0.875 | 0.886 | 0.960 |
| noise | 0.506 | 0.503 | 0.928 | 0.653 | 0.573 |

Die Ergebnisse zeigen eine gute Trennung auf sauberen Testdaten und einen
deutlichen Robustheitsverlust bei Rauschen. Zusatzexperimente zu Denoising,
Thresholds, SNR-Stufen und Embedding-Strukturen liegen unter `results/`.

## Relevante Skripte

- `train.py`: Training, Evaluation, Checkpointing und Visualisierungen.
- `predict.py`: Segmentweise Vorhersage und laufende Risikoaggregation.
- `prepare_data.py`: Datenaufbereitung und Vereinheitlichung.
- `download_mlaad.py`: Download des synthetischen Datensatzanteils.
- `embedding_visualization.py`: Visualisierung der Merkmalsräume.
- `sweep_experiments.py`: Threshold- und SNR-Vergleiche.
- `denoising_experiment.py`: Experimente zur Störgeräuschrobustheit.
- `game_app.py`: Optionale interaktive Demonstrationsanwendung.

## Ergebnisartefakte

- `results/main/best_classifier.pt`: Bestes Modell inklusive Metadaten.
- `results/main/test_metrics.json`: Testmetriken für die Hauptauswertung.
- `results/main/visualizations/`: Lernkurven, Konfusionsmatrizen, ROC-/PR-Kurven und Score-Verteilungen.
- `results/denoising/`: Denoising-Auswertung.
- `results/sweeps/`: Threshold- und SNR-Sweeps.
- `results/embeddings/`: PCA-Embedding-Visualisierung.

## Technischer Rahmen

- Python 3.12.
- PyTorch, Torchaudio und Transformers.
- CUDA-fähiges GPU-Setup möglich; CPU-Fallback dokumentiert.
- Reproduzierbarer Ablauf über Skripte für Datenaufbereitung, Training, Inferenz und Analyse.

## Fazit

Das Projekt stellt eine nachvollziehbare Pipeline zur Erkennung deutscher
Audio-Deepfakes bereit. Besonders relevant ist die Kombination aus
selbstüberwachter Merkmalsextraktion, leichtgewichtigem Klassifikator und
Robustheitsauswertung unter Störungen, da genau diese Aspekte für Vishing-Abwehr
in realistischeren Kommunikationssituationen entscheidend sind.
