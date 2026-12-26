# FruitSpoil AI

FruitSpoil AI is an IoT-based early-warning system for fruit storage deterioration. The current repository implements the data-pipeline foundation and research infrastructure for banana storage deterioration analysis. The predictive AI architecture is planned but not yet implemented.

## Development status
- Implemented: data ingestion contracts, validation profiles, non-destructive cleaning, feature engineering, split-aware preparation, Bath Banana CSV preparation, dataset inventory/compatibility/label analysis.
- Planned: predictive models, sensor synchronization, reporting, hardware integration, real-world validation.

## Installation
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Development
```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider
.\.venv\Scripts\ruff.exe check --no-cache .
.\.venv\Scripts\ruff.exe format --no-cache --check .
```

## Architecture
- `src/fruitspoil/ingestion`: contracts, inventory
- `src/fruitspoil/validation`: profiles, validators, compatibility, label analysis
- `src/fruitspoil/cleaning`: non-destructive cleaning
- `src/fruitspoil/features`: engineering, discovery, assessment
- `src/fruitspoil/preparation`: generic Observation preparation and Bath Banana-specific preparation
- `src/fruitspoil/synchronization`, `reporting`: placeholders

## Scientific limitations
Real-world spoilage prediction has not been validated. Tests verify pipeline/contract behavior on synthetic fixtures only.
