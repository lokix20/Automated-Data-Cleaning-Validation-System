# Automated Data Cleaning & Validation System

An end-to-end backend **Data Gatekeeper** that automatically profiles, cleans, transforms, and validates any tabular CSV dataset using rule-based checks, statistical & ML imputation, NLP semantic classification, and multi-model AI anomaly detection.

---

## Architecture & Pipeline Flow

```text
Raw Dataset (CSV)
  ├──► Module 1: Profile & Metadata Intelligence  ──► profiling_report.json + PNG heatmaps
  ├──► Module 2: Clean & Transform Pipeline       ──► cleaned_data.csv + cleaning_log.json + transformed_features.csv
  ├──► Module 3: AI Validation & Anomaly Engine   ──► validation_report.json + ROC/CM plots
  └──► Module 4: Orchestrator (CLI / API / Docker)──► pipeline_summary.json + Gatekeeper Verdict (PASS/WARN/FAIL)
```

---

## Features Across All 4 Modules

1. **Module 1 — Advanced Data Profiling & Metadata Intelligence (`src/module1_profiling/`)**
   - Logical dtype inference, semantic type classification (`ID`, `EMAIL`, `PHONE`, `DATE`, `POSTCODE`, `NAME`, `NUMERIC`, `CATEGORICAL`, `TEXT`), mixed-type detection, and PII detection.
   - Missing-value matrix & co-missingness pairs, cardinality analysis, descriptive moments, IQR outlier detection, and correlation matrix.
   - Profiling rule engine + backend-generated `missing_heatmap.png`, `outlier_distribution.png`, and `correlation_heatmap.png`.

2. **Module 2 — Advanced Data Cleaning & Transformation Pipeline (`src/module2_cleaning/`)**
   - Expected schema inference (types, ranges, formats, canonical categories).
   - Exact & blocked fuzzy duplicate removal (`SequenceMatcher`), phone/email/postcode/ISO-date normalization, categorical alias & case standardization, range fixes, and temporal consistency enforcement.
   - 4 imputation engines (`StatisticalImputer`, `KNNMLImputer`, `RegressionImputer`, `IterativeMLImputer`) with `auto` holdout RMSE benchmarking.
   - Derived feature extraction, `RobustScaler` + `OneHotEncoder` matrix export (`transformed_features.csv`), and 4-dimension before/after Data Quality Scoring.

3. **Module 3 — AI Validation, Anomaly Detection & Rule Engine (`src/module3_validation/`)**
   - Rule-based syntax, range, category, uniqueness, and temporal validators.
   - TF-IDF + LogisticRegression **NLP Column Classifier** to detect mislabeled columns and semantic mismatches.
   - 3-model anomaly ensemble: `IsolationForest`, `LocalOutlierFactor`, and a PyTorch `TabularAutoencoder`.
   - Impossible-value checks, placeholder/shared-PII detection, PSI + Kolmogorov-Smirnov data drift detection, and Precision/Recall/F1/ROC-AUC evaluation with ROC & Confusion Matrix plots.

4. **Module 4 — Integration, Orchestration & Production Engineering (`src/module4_pipeline/`)**
   - Single-command CLI (`pipeline.py`), FastAPI REST API (`src/module4_pipeline/api.py`), YAML config (`config/pipeline_config.yaml`), structured logging, Pydantic JSON schemas, `Dockerfile`, `docker-compose.yml`, GitHub Actions CI (`.github/workflows/ci.yml`), and DVC / Git LFS data versioning (`dvc.yaml`, `.gitattributes`).

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the End-to-End Pipeline CLI
```bash
python pipeline.py --input data/hr_dataset.csv --output results/ --export-schemas
```

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Run via FastAPI
```bash
uvicorn src.module4_pipeline.api:app --host 0.0.0.0 --port 8000
```

### 5. Run via Docker
```bash
docker build -t data-gatekeeper .
docker run --rm -v "${PWD}/results:/app/results" data-gatekeeper --input data/hr_dataset.csv --output results/
```

---

## Documentation & Presentations

- Architecture: [docs/architecture.md](docs/architecture.md)
- API & Schema Reference: [docs/api_reference.md](docs/api_reference.md)
- JSON Schemas: [docs/schemas/](docs/schemas/)
- Module Presentations: [docs/presentations/](docs/presentations/)
