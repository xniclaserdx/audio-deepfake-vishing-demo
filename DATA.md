# Datenbeschaffung und Aufbereitung

Das Projekt erwartet am Ende diese lokale Ordnerstruktur:

```text
data/
  real/
    *.wav
  fake/
    *.wav
```

Die Rohdaten sind nicht Teil der Abgabe-Zip. Gründe: Dateigröße, externe
Lizenzbedingungen und Zugriffsvoraussetzungen der Datensätze.

## Verwendete Datengrundlage

- **Synthetische Sprache:** MLAAD, deutscher Anteil.
- **Authentische Sprache:** M-AILABS, deutscher Anteil.
- **Einheitliches Format im Training:** Mono, 16 kHz, drei Sekunden pro Segment.

## 1. MLAAD herunterladen

MLAAD wird über Hugging Face als `mueller91/MLAAD` bereitgestellt.

Wichtig:

- Vor dem Download muss man bei Hugging Face angemeldet sein.
- Die Dataset-Bedingungen müssen auf der Hugging-Face-Seite akzeptiert werden.
- Für diese Arbeit wird nur der deutsche Anteil benötigt.
- Die aktuelle MLAAD-Lizenz ist nicht-kommerziell (`CC BY-NC 4.0`).

Login:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
hf auth login
```

Dataset-Seite:

```text
https://huggingface.co/datasets/mueller91/MLAAD
```

Deutschen Anteil mit dem Hilfsskript laden:

```powershell
python download_mlaad.py --cache-dir hf-cache --output data\raw\MLAAD_fake_de
```

Vorherige Größenschätzung ohne Download:

```powershell
python download_mlaad.py --estimate-only --cache-dir hf-cache --output data\raw\MLAAD_fake_de
```

## 2. M-AILABS herunterladen

M-AILABS wurde als Quelle authentischer deutscher Sprache verwendet.

Projektseite:

```text
https://github.com/i-celeste-aurora/m-ailabs-dataset
```

Dort den deutschen `de_DE`-Archivteil herunterladen und entpacken. Der Datensatz
ist groß; ein Laufwerk mit ausreichend Speicherplatz ist erforderlich.

## 3. Trainingsstruktur erzeugen

Aus beiden Rohdatensätzen wird die für `train.py` erwartete Struktur erstellt:

```powershell
python prepare_data.py `
  --real-root path\to\m-ailabs\de_DE `
  --fake-root data\raw\MLAAD_fake_de `
  --output data `
  --limit-per-class 5000
```

Für einen schnellen Smoke-Test kann `--limit-per-class` auf `100` oder `500`
gesetzt werden. Für die in der Arbeit berichteten Hauptergebnisse wurde eine
balancierte Stichprobe mit 5000 Dateien pro Klasse vorbereitet.

Falls die MLAAD-Ordnernamen lokal anders aussehen, die Filterbegriffe anpassen:

```powershell
python prepare_data.py `
  --real-root path\to\m-ailabs\de_DE `
  --fake-root data\raw\MLAAD_fake_de `
  --fake-include de de_DE deutsch german `
  --output data
```

## 4. Training starten

```powershell
python train.py --data-dir data --epochs 10 --batch-size 8
```

Das Trainingsskript balanciert die Klassen standardmäßig auf die kleinere Klasse.
Trotzdem ist eine bereits balancierte vorbereitete Datenstruktur für die
Nachvollziehbarkeit am einfachsten.

## Hinweis zur Abgabe

Die Abgabe-Zip enthält nur Quellcode, Dokumentation, den kleinen Checkpoint und
Ergebnisartefakte. Die Datensätze müssen bei Bedarf über die oben genannten
Quellen erneut bezogen werden.
