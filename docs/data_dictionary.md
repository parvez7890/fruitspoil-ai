# Data Dictionary

## Observation contract
- `observation_id`: required non-blank string.
- `timestamp`: optional, timezone-aware, normalized to UTC; naive rejected.
- `device_id`, `sensor_id`, `site_id`, `batch_id`: optional non-blank strings.
- `commodity`: defaults to `banana`.
- `source`: optional non-blank string.
- `measurements`: list of `Measurement`.
- `labels`: mapping.

## Measurement
- `value`: finite float.
- `unit`: non-blank string.
- `sensor_type`: non-blank string.
- `quality_status`: one of `valid`, `suspect`, `invalid`, `unknown` (default `unknown`).

## DataSource
- `type`: one of `public_dataset`, `controlled_lab`, `commercial_device`.
- `dataset_id`, `source_reference`: optional non-blank.

## Validation profiles
- research: no required optional metadata.
- pilot: requires timestamp, device_id, sensor_id, site_id, batch_id.
- production: requires same fields; only commercial_device; rejects unknown quality status.

## Missing values
- Preserved; no imputation.
- `Unnamed: 0` is treated as an index column for numeric checks and missing-value counts.

## Unverified fields
- Bath Banana labels 1-5 meaning unverified.
- Sensor units and biological thresholds not established in this repository.
