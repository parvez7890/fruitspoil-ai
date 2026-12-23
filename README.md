# FruitSpoil AI

**An IoT-driven early-warning system for fruit storage quality.**

FruitSpoil aims to help farmers, traders, and storage operators detect changing fruit-storage conditions and identify early signals associated with ripening and spoilage. The initial research focus is bananas.

> **Development status:** Early development. The AI architecture has been outlined, and the project is entering Stage 2: Dataset Acquisition & Preparation. No production-grade prediction performance, warning lead time, or biological diagnosis has been validated.

## AI architecture

The planned system has three independent intelligence heads:

1. **Ripening and spoilage prediction** — a unified condition assessment, initially targeting Optimal/Fresh, Ripening Shift, and Major Spoilage.
2. **Thermal exposure risk** — assesses exposure-related risk separately from biological spoilage predictions. Ambient temperature alone must not be presented as confirmed fruit chilling injury.
3. **Sensor health and environmental diagnostics** — identifies missing, implausible, stuck, drifting, or otherwise suspicious sensor behaviour and helps distinguish sensor faults from environmental changes.

A reliability and decision layer will manage sensor-health gating, out-of-envelope conditions, persistence, hysteresis, and abstention when evidence is insufficient. The heads remain independent; thermal risk annotates rather than silently overwrites the raw spoilage prediction.

Model choices, sensor inclusion, thresholds, and calibration remain experimental decisions. They must be supported by appropriately collected and independently validated data.

## Current development stage

### Stage 2 — Dataset Acquisition & Preparation

The objective is to create a traceable, scientifically useful dataset and a reproducible preparation pipeline before attempting final model training.

| Phase | Scope |
|---|---|
| 2.0 | Repository and development infrastructure |
| 2.1 | Scientific research and dataset discovery |
| 2.2 | Data architecture and dictionary |
| 2.3 | Data acquisition and ingestion |
| 2.4 | Ground truth and collection protocol |
| 2.5 | Processing and quality pipeline |
| 2.6 | Dataset analysis and readiness audit |

This repository currently provides the Phase 2.0 foundation. Later phases will add the corresponding research, data definitions, pipelines, and reports.

## Repository structure

- `configs/` — version-controlled configuration, without credentials or private measurements.
- `data/public_sandbox/` — public datasets used for exploration; provenance and licensing must be recorded.
- `data/controlled_lab/` — controlled experiment data. Raw data is not committed.
- `data/commercial_pilot/` — private pilot data. Raw data is not committed.
- `docs/` — research notes, data dictionary, and collection protocols.
- `src/fruitspoil/` — installable Python package for ingestion, validation, cleaning, synchronization, features, and reporting.
- `tests/` — automated tests.
- `notebooks/` — exploratory notebooks.
- `reports/` — generated analysis and audit reports.
- `scripts/` — command-line utilities.

## Requirements

- Python 3.11 or newer.
- Git.
- Windows PowerShell, macOS, or Linux.

## Setup (Windows PowerShell)

Clone the repository and enter its directory:

```powershell
git clone https://github.com/parvez7890/fruitspoil-ai.git
cd fruitspoil-ai
```

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project and development tools:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, you can run the environment's Python directly using `.venv\Scripts\python.exe`.

## Setup (macOS / Linux)

```bash
git clone https://github.com/parvez7890/fruitspoil-ai.git
cd fruitspoil-ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run checks

Run automated tests:

```bash
python -m pytest
```

Check code style:

```bash
ruff check .
ruff format --check .
```

## Data handling and scientific integrity

- Store timestamps in UTC and retain original source/timezone metadata when available.
- Keep batch, site, cultivar, maturity, storage context, sensor identity, units, calibration status, and provenance traceable.
- Do not commit raw datasets, commercial pilot data, credentials, or personally identifiable customer information.
- Record source URLs, access dates, licences, transformations, and restrictions before using external datasets.
- Public datasets are exploratory until transferability to the target storage environment is demonstrated.
- Do not treat operator feedback alone as biological ground truth.
- Keep biological inspection labels and timestamps separate from sensor observations.
- Evaluate generalisation using independent batch/site/time splits rather than random row splits. Fit preprocessing and calibration only within training folds.
- Report more than accuracy: include false alarms per batch-week, warning lead time, class recall, precision-recall performance, calibration, and unseen-batch/site performance when the data supports them.
- Do not claim a biological cause from a sensor anomaly or a model explanation alone.

## Development principles

1. Preserve raw observations and provenance; write cleaned/derived outputs separately.
2. Validate schemas, units, timestamps, sensor identity, and missingness explicitly.
3. Make transformations reproducible and configurable.
4. Add tests for data contracts and edge cases.
5. Document assumptions and unresolved questions rather than silently filling gaps.
6. Never present unvalidated thresholds or model outputs as production facts.

## License and use

See [LICENSE](LICENSE). The repository is public for visibility and collaboration; public visibility does not by itself grant permission to reuse the code.
