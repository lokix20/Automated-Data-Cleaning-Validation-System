# API Reference & Integration Guide

## 1. Python SDK Usage

### Module 1 — Profiling
```python
from src.module1_profiling import profile_dataset

report = profile_dataset("data/hr_dataset.csv", output_dir="results/")
print(report.pii_columns, report.suspicious_columns)
```
- **Output**: `results/profiling_report.json` + `results/plots/profiling/*.png`
- **Schema**: [profiling_report.schema.json](schemas/profiling_report.schema.json)

### Module 2 — Cleaning
```python
from src.module2_cleaning import clean_dataset

cleaned_df, cleaning_log = clean_dataset("data/hr_dataset.csv", output_dir="results/")
print(cleaning_log.quality_before.overall_score, "->", cleaning_log.quality_after.overall_score)
```
- **Output**: `results/cleaned_data.csv`, `results/transformed_features.csv`, `results/cleaning_log.json`
- **Schema**: [cleaning_log.schema.json](schemas/cleaning_log.schema.json)

### Module 3 — AI Validation
```python
from src.module3_validation import validate_dataset

val_report = validate_dataset("results/cleaned_data.csv", output_dir="results/")
print(val_report.gatekeeper_status, val_report.overall_health_score)
```
- **Output**: `results/validation_report.json` + `results/plots/validation/*.png`
- **Schema**: [validation_report.schema.json](schemas/validation_report.schema.json)

### Module 4 — End-to-End Orchestrator
```python
from src.module4_pipeline import run_pipeline

result = run_pipeline("data/hr_dataset.csv", "results/", export_schemas=True)
```

---

## 2. CLI Usage

```bash
python pipeline.py --input data/hr_dataset.csv --output results/ --export-schemas
```

Flags:
- `--input, -i` (required): Input CSV path
- `--output, -o` (required): Output directory
- `--config, -c`: Custom YAML configuration file
- `--reference, -r`: Baseline CSV for data drift detection
- `--skip-plots`: Disable matplotlib PNG generation
- `--export-schemas`: Export JSON Schemas to `<output>/schemas/`
- `--strict`: Exit with code `2` if `gatekeeper_status == "FAIL"`
- `--log-level`: `DEBUG`, `INFO`, `WARNING`, or `ERROR`

---

## 3. FastAPI REST Service

Start the server:
```bash
uvicorn src.module4_pipeline.api:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` — Health probe
- `POST /profile` — Upload CSV → `ProfilingReport` JSON
- `POST /clean` — Upload CSV → `CleaningLog` + preview rows
- `POST /validate` — Upload CSV → `ValidationReport` JSON
- `POST /run-pipeline` — Upload CSV → Full gatekeeper run
