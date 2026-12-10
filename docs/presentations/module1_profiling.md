# Module 1 Presentation — Advanced Data Profiling & Metadata Intelligence

## Slide 1: Problem & Goal
- Raw enterprise datasets arrive with silent corruption: mixed types, inconsistent categories, hidden PII, and missing patterns.
- **Module 1** acts as the inspection layer before any cleaning or ML model touches the data.

## Slide 2: Architecture (`src/module1_profiling/`)
- **Metadata Extraction (`metadata_engine.py`)**: Logical dtype inference, semantic classification (`ID`, `EMAIL`, `PHONE`, `DATE`, `POSTCODE`, `NAME`, `NUMERIC`, `CATEGORICAL`, `TEXT`), mixed-type breakdown, and PII detection.
- **Profiling Engine (`profiling_engine.py`)**: Missing-value matrix & co-missing pairs, cardinality ratios, descriptive statistics (mean, quartiles, skew, kurtosis, IQR outliers), and Pearson correlation matrix.
- **Rule Engine (`rule_engine.py`)**: Flags PII exposure, high missingness, constant columns, format anomalies, and negative values in non-negative fields.
- **Backend Visualizations (`visualizer.py`)**: `missing_heatmap.png`, `outlier_distribution.png`, `correlation_heatmap.png`.

## Slide 3: Key Findings on `hr_dataset.csv`
- **Shape**: 1,015 rows × 13 columns, including 15 exact duplicate rows.
- **PII Columns Flagged**: `name`, `email`, `phone`.
- **Anomalies Surfaced**:
  - `phone`: leading `-` sign on 10-digit numbers and 26 short 6-digit entries.
  - `department`: casing/abbreviation drift (`HR`, `human resources`, `Human Resources`, `Fin.`, `Finance`, `Engg`, `Engineering`).
  - `postcode`: mixed formats (`123`, `ABC123`, `9999999`).
  - `absenteeism_days`: negative values down to `-10`.
  - `performance_score`: values outside `[1, 5]` (`0.0` to `10.0`).

## Slide 4: Output Contract
- Machine-readable `profiling_report.json` validated via Pydantic (`ProfilingReport`) and exported JSON Schema.
