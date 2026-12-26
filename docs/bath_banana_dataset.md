# Bath Banana Dataset

Source: University of Bath (`10.15125/BATH-01459`, paper `10.1109/JSEN.2025.3528250`), recorded in `configs/dataset_registry.json`.

## Characteristics
- 4 subsets: `ds_34` (27 features; 18,819 train / 8,066 test), `Spect` (18; 15,886 / 6,809), `TPHiS` (21; 22,865 / 9,800), `VOC` (3; 18,819 / 8,066).
- `production_validation_eligible: false`, compatibility status `REVIEW`, `automatic_merging_allowed: false`.

## Limitations
- Not a verified spoilage-onset dataset.
- No timestamps; no batch or site IDs; unknown cultivar; unverified feature units; partially documented sensor models; unknown sampling frequency.
- Observed label values `[1, 2, 3, 4, 5]` meaning unverified; must not be treated as spoilage labels.
- Cannot establish independent-batch/site/time generalization or real-world spoilage prediction.
- Row order and `Unnamed: 0` are not timestamps.
- Overlapping subsets are not independent validation groups.
- Permitted: exploratory feature discovery, descriptive assessment, compatibility review.
- Prohibited: treating labels as spoilage, merging subsets automatically, claiming real-world spoilage prediction.
