# FruitSpoil AI — Project Handover

Handover snapshot for continuing engineering work on `fruitspoil-ai`.

> **Scientific status:** Early Stage 2 data-pipeline foundation. The **predictive AI architecture is planned, not yet implemented**. **Real-world spoilage prediction has not been validated.** Passing **101 software tests** verifies pipeline/contract behavior on synthetic fixtures only — it does **not** establish AI accuracy, warning lead time, or biological diagnosis.

---

## 1. Purpose & Target Application

- **Project:** FruitSpoil AI — IoT-based early-warning system for fruit storage deterioration.
- **Initial commodity / market:** Bananas (`India`), application `storage_deterioration_early_warning` (`configs/data.yaml`, `schema_version: "0.2"`, `configuration_status: "research_stage"`).
- **Planned AI architecture (not yet implemented):**
  1. Ripening and spoilage prediction (unified condition assessment).
  2. Thermal exposure risk (separate from biological spoilage; ambient temperature alone must not be presented as confirmed chilling injury).
  3. Sensor health and environmental diagnostics.
  - Planned reliability/decision layer will manage sensor-health gating, out-of-envelope checks, persistence, hysteresis, and abstention.

## 2. Current Repository Architecture

Installable Python package `fruitspoil-ai` (`0.1.0`, `pyproject.toml`, `requires-python = ">=3.11"`). Verified environment: Python `3.14.11`, pandas `3.1.2`.

- `configs/`
  - `data.yaml` (`schema_version: "0.2"`) — project/biological/storage context, UTC timestamp policy, split strategy (`grouped_by_batch_site_and_time`, `random_row_split_allowed: false`), missingness, validation, and external-data defaults.
  - `sensors.yaml` (`schema_version: "0.1"`) — provisional sensor registry (all sensors `enabled: false`, `provisional: true`).
  - `dataset_registry.json` (`schema_version: "1.0"`) — provenance and metadata registry (`bath_banana`, `production_validation_eligible: false`).
- `src/fruitspoil/`
  - `ingestion/`: `contracts.py` (canonical Pydantic v2 models), `inventory.py` (non-destructive CSV discovery & SHA-256 inventory).
  - `validation/`: `profiles.py` & `observation_validator.py` (immutable stage profiles), `dataset_validator.py` (X/Y CSV validation), `dataset_compatibility.py` (metadata compatibility assessment), `label_analysis.py` (label distribution analysis).
  - `cleaning/`: `cleaner.py` (non-destructive CSV cleaning with transformation/warning logs).
  - `features/`: `engineering.py` (reusable `Observation` feature extraction), `discovery.py` (training-split exploratory feature discovery), `assessment.py` (training-split descriptive feature/label assessment).
  - `preparation/`: `training_data.py` (currently holds **both** generic split-aware `Observation` preparation and Bath-specific CSV preparation).
  - `synchronization/`: placeholder (`__init__.py` only).
  - `reporting/`: placeholder (`__init__.py` only).
- `scripts/`: `audit_dataset.py`, `clean_dataset.py`, `validate_dataset.py`, `inspect_features.py`.
- `docs/`: `README.md`, `protocols/README.md` (Stage 2.4 placeholder), `research/` (placeholder), `data_dictionary/` (placeholder), and this handover file.
- `tests/`: 12 unit/regression test modules (`101 passed`).
- **Local-only gitignored directories:** `data/` (payloads never committed), `reports/` (generated JSON outputs never committed), `.venv/`.

## 3. Ingestion Contracts & Validation Profiles

Defined in `src/fruitspoil/ingestion/contracts.py` (`schema_version: "1.0"`, `ConfigDict(extra="forbid")`):

- **`DataSource`:** `type` in `{"public_dataset", "controlled_lab", "commercial_device"}`, optional non-blank `dataset_id` / `source_reference`.
- **`Measurement`:** finite `float` `value`, non-blank `unit` and `sensor_type`, `quality_status` in `{"valid", "suspect", "invalid", "unknown"}` (default `"unknown"`).
- **`Observation`:** required non-blank `observation_id`, optional `timestamp` (**timezone-aware inputs normalized to UTC via `.astimezone(UTC)` preserving the represented instant; naive timestamps rejected**), optional non-blank `device_id`, `sensor_id`, `site_id`, `batch_id`, `commodity` (default `"banana"`), `source`, `measurements`, and `labels`.

Validation profiles (`src/fruitspoil/validation/profiles.py`, `observation_validator.py`):

- `research`: no required optional metadata fields; all source types allowed.
- `pilot`: requires `timestamp`, `device_id`, `sensor_id`, `site_id`, `batch_id`; all source types allowed.
- `production`: requires `timestamp`, `device_id`, `sensor_id`, `site_id`, `batch_id`; only `commercial_device` allowed; rejects `quality_status == "unknown"`. Suspect/invalid measurements are preserved with warnings.

## 4. Feature Engineering & Split-Aware Preparation

- **Feature engineering (`src/fruitspoil/features/engineering.py`):**
  - `engineer_observations(observations, window=timedelta(hours=24), minimum_window_observations=3)` extracts presence/quality indicators, direct values (only when `quality_status == "valid"` and unit is not in `UNVERIFIED_UNITS`), provenance metadata, and trailing time-window summaries (`count`, `mean`, `std`, `min`, `max`, `trend_per_hour`) scoped per `(device_id, sensor_id, site_id, batch_id, source, measurement_name, unit, sensor_type)`.
  - `gas`/`voc`/`tgs*`/`sgp*` features are tagged `status="experimental"`. No imputation and no spoilage inference.
- **Split-aware preparation (`src/fruitspoil/preparation/training_data.py`):**
  - `prepare_observation_splits()` enforces non-empty `train`/`validation`/`test`, zero cross-split observation ID overlap, training-derived feature manifest, rejection of evaluation-only features and metadata drift, split-isolated trailing windows, and separate `features` vs. `labels`.
  - The same file also contains legacy Bath-specific CSV helpers (`prepare_pair`, `prepare_all`, `main`) that preserve original train/test splits without imputation.

## 5. Bath Banana Dataset Limitations

Source: University of Bath (`10.15125/BATH-01459`, paper `10.1109/JSEN.2025.3528250`), recorded in `configs/dataset_registry.json`:

- **4 subsets:** `ds_34` (27 features; 18,819 train / 8,066 test), `Spect` (18; 15,886 / 6,809), `TPHiS` (21; 22,865 / 9,800), `VOC` (3; 18,819 / 8,066).
- **Eligibility:** `production_validation_eligible: false`, compatibility status `REVIEW`, `automatic_merging_allowed: false`.
- **Known limitations:** not a verified spoilage-onset dataset; no timestamps; no batch or site IDs; unknown cultivar; unverified feature units; partially documented sensor models; unknown sampling frequency; observed label values `[1, 2, 3, 4, 5]` with meaning **unverified** (ripeness-related classification — **must not** be treated as spoilage labels without verification).
- Cannot establish independent-batch/site/time generalization or real-world spoilage prediction.

## 6. Completed Engineering Milestones

1. **Repository & hygiene baseline:** `.gitattributes` (LF endings for source/config/docs, CRLF for Windows scripts), duplicate `configs/dataset_registry,json` removed, `inspect_features.py` moved to `scripts/inspect_features.py`, all Python files Ruff-formatted with AST equality verified.
2. **Engineering correctness fixes:**
   - `assessment.py`: fixed case-sensitive filenames (`_x_train.csv` / `_y_train.csv`).
   - `dataset_validator.py`: excluded only explicit `Unnamed: 0` from numeric feature checks and label distribution analysis (other `Unnamed:*` columns retained); renumbered check comments `Check 1`–`Check 6`.
   - `contracts.py`: UTC normalization for timezone-aware `Observation.timestamp` values (naive timestamps still rejected).
   - `test_project_structure.py`: added `preparation` package check.
3. **Isolated test coverage expansion:** added synthetic `tmp_path` unit/regression suites across `inventory`, `cleaner`, `dataset_compatibility`, `label_analysis`, `discovery`, `assessment`, `dataset_validator`, and `contracts` (`60` → `101` passing tests).
4. **Local-only data pipeline runs (gitignored):** Bath inventory, validation (pre-fix report preserved untouched), cleaning, label analysis, feature discovery, feature assessment, compatibility report, and CSV preparation exist locally on the original workstation only.

## 7. Verification Commands & Baseline

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -v
.\.venv\Scripts\ruff.exe check --no-cache .
.\.venv\Scripts\ruff.exe format --no-cache --check .
```

Baseline at this commit:
- **pytest:** `107 passed` (synthetic fixtures only; does not require local `data/` payloads).
- **ruff check:** `All checks passed!`
- **ruff format --check:** clean across all Python files.

## 8. Known Limitations & Batch 4 Observations

1. **Pandas 3.x `StringDtype` compatibility in `src/fruitspoil/cleaning/cleaner.py`:**
   - Line 33 checks `if not pd.api.types.is_object_dtype(frame[column]): continue`. Under pandas `3.1.2`, `pd.read_csv()` infers string columns as `StringDtype` rather than `object`, so that conversion branch only triggers for genuine `object`-dtype columns. Decide whether to accept `is_string_dtype` as well.
2. **`PROJECT_ROOT` coupling in `src/fruitspoil/features/discovery.py`:**
   - `inspect_dataset()` calls `x_path.relative_to(PROJECT_ROOT)` unconditionally (line 57), raising `ValueError` for directories outside `PROJECT_ROOT` unless `PROJECT_ROOT` is monkeypatched.
3. **Header-only CSV feature classification in `src/fruitspoil/features/discovery.py`:**
   - `pd.read_csv()` assigns `object` dtype to empty columns, so header-only CSVs classify those columns under `non_numeric_columns` instead of `features`/`constant_features`.
4. **Other open items:**
   - `dataset_validator.py`'s `missing_values` check still counts missing cells across all columns including `Unnamed: 0`.
   - `synchronization/`, `reporting/`, `docs/research/`, `docs/data_dictionary/`, and `docs/protocols/README.md` (Stage 2.4 protocol) remain placeholders.
   - `README.md` still describes the earlier Phase 2.0 state and has not yet been refreshed.
   - No adapter bridges Bath CSVs into `Observation` records; Bath only provides `train`/`test` splits while `prepare_observation_splits()` requires `train`/`validation`/`test`.

## 9. Next Planned Milestone (Batch 5 — Not Started)

Separate Bath Banana CSV preparation from generic `Observation` preparation:
- Move `prepare_pair`, `prepare_all`, and `main` (plus Bath-specific constants) from `src/fruitspoil/preparation/training_data.py` into `src/fruitspoil/preparation/bath_banana.py`.
- Keep temporary backward-compatible re-exports for `prepare_pair` and `prepare_all` in `training_data.py`.
- Add synthetic unit tests for Bath preparation (`tests/test_bath_preparation.py`).
- Follow-on Batch 6: refresh `README.md`, add `docs/research/` and `docs/data_dictionary/` records, and advance toward Stage 2.4 controlled-lab collection protocols.


## 10. Batch 6 Documentation & Research Readiness

- Added `README.md`, `docs/pipeline_architecture.md`, `docs/data_dictionary.md`, `docs/bath_banana_dataset.md`.
- Updated this handover for the Batch 5 baseline.
- Current Git baseline after Batch 5: `20d326a52d39073456c005446d1bb57332e27a8e`.
