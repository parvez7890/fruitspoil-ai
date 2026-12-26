# Pipeline Architecture

## Data ingestion
- `src/fruitspoil/ingestion/contracts.py`: Pydantic v2 models `DataSource`, `Measurement`, `Observation`.
- `src/fruitspoil/ingestion/inventory.py`: non-destructive CSV discovery and SHA-256 inventory.

## Validation
- `src/fruitspoil/validation/profiles.py`, `observation_validator.py`: research/pilot/production profiles.
- `src/fruitspoil/validation/dataset_validator.py`: X/Y CSV structural and numerical validation.
- `src/fruitspoil/validation/dataset_compatibility.py`: metadata compatibility assessment.
- `src/fruitspoil/validation/label_analysis.py`: label distribution analysis.

## Cleaning
- `src/fruitspoil/cleaning/cleaner.py`: non-destructive CSV cleaning with transformation/warning logs.

## Feature engineering and preparation
- `src/fruitspoil/features/engineering.py`: reusable Observation feature extraction.
- `src/fruitspoil/features/discovery.py`: training-split exploratory feature discovery.
- `src/fruitspoil/features/assessment.py`: training-split descriptive feature/label assessment.
- `src/fruitspoil/preparation/training_data.py`: generic split-aware Observation preparation.
- `src/fruitspoil/preparation/bath_banana.py`: Bath Banana-specific CSV preparation.

## Split-aware safeguards
- Non-empty train/validation/test.
- Zero cross-split observation ID overlap.
- Training-derived feature manifest.
- Rejection of evaluation-only features and metadata drift.
- Split-isolated trailing windows.
- Separate features vs labels.

## Reporting and synchronization
- `src/fruitspoil/reporting/`, `src/fruitspoil/synchronization/`: placeholders.
