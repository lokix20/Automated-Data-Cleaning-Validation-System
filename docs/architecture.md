# System Architecture — Automated Data Cleaning & Validation System

## Overview

The **Automated Data Cleaning & Validation System** is a production-ready backend **Data Gatekeeper** that inspects any tabular CSV dataset before downstream Analytics, Data Science, Engineering, Operations, or Compliance teams consume it.

```mermaid
flowchart LR
    RAW["Raw Dataset (CSV)"] --> M1["Module 1: Profile & Metadata Intelligence"]
    M1 -->|profiling_report.json + PNG heatmaps| M2["Module 2: Clean & Transform Pipeline"]
    M2 -->|cleaned_data.csv + cleaning_log.json| M3["Module 3: AI Validation & Anomaly Engine"]
    M3 -->|validation_report.json + ROC/CM plots| GATE{"Gatekeeper Verdict\nPASS / WARN / FAIL"}
    CFG["config/pipeline_config.yaml"] --> M1
    CFG --> M2
    CFG --> M3
    ORCH["Module 4: PipelineOrchestrator (CLI / FastAPI / Docker / CI)"] --> M1
    ORCH --> M2
    ORCH --> M3
```

## Module Breakdown

1. **Module 1 (`src/module1_profiling/`) — Profiling & Metadata Intelligence**
   - `metadata_engine.py`: Logical dtype inference, semantic classification (`ID`, `EMAIL`, `PHONE`, `DATE`, `POSTCODE`, `NAME`, `NUMERIC`, `CATEGORICAL`, `TEXT`), mixed-type detection, and dual-signal PII flagging.
   - `profiling_engine.py`: Missing-value matrix summary, cardinality analysis, numeric distribution moments, IQR outlier counts, and correlation matrix.
   - `rule_engine.py`: Flags suspicious columns, inconsistent formats, negative values in non-negative semantics, and PII exposure.
   - `visualizer.py`: Generates `missing_heatmap.png`, `outlier_distribution.png`, and `correlation_heatmap.png`.

2. **Module 2 (`src/module2_cleaning/`) — Cleaning & Transformation Pipeline**
   - `schema_inference.py`: Builds `ExpectedColumnSchema` rules (types, ranges, formats, allowed categories).
   - `normalizer.py`: Exact + blocked fuzzy deduplication (`SequenceMatcher`), whitespace/case/alias canonicalization, phone/email/postcode/date normalization, range clamping/quarantine, and cross-column temporal consistency.
   - `imputers.py`: `StatisticalImputer`, `KNNMLImputer`, `RegressionImputer` (Ridge), and `IterativeMLImputer` (MICE with `BayesianRidge`), plus `auto` benchmarking via 10% holdout masking.
   - `transformer.py`: Derived feature extraction (`tenure_days`, `is_active`) and scaled/one-hot encoded ML matrix (`transformed_features.csv`).
   - `quality_scorer.py`: Computes 4-dimension (Completeness, Uniqueness, Validity, Consistency) quality scores before and after cleaning.

3. **Module 3 (`src/module3_validation/`) — AI Validation, Anomaly Detection & Rule Engine**
   - `rule_validator.py`: Syntax, range, category, uniqueness, and cross-column temporal validation.
   - `nlp_classifier.py`: TF-IDF char n-gram + `LogisticRegression` semantic header classifier paired with pure value-based inference to detect mislabeled columns and semantic mismatches.
   - `anomaly_detector.py`: Ensemble of `IsolationForest`, `LocalOutlierFactor`, and PyTorch `TabularAutoencoder` (`nn.Module` MSE reconstruction error).
   - `error_drift.py`: Impossible values, synthetic placeholder/shared-PII patterns, and Population Stability Index (PSI) + Kolmogorov-Smirnov (KS) drift checks.
   - `evaluator.py`: Precision, Recall, F1, ROC-AUC, Confusion Matrix, `roc_curves.png`, and `confusion_matrices.png`.

4. **Module 4 (`src/module4_pipeline/`) — Integration, Orchestration & Production Engineering**
   - `orchestrator.py`: End-to-end execution with structured logging, YAML config, Pydantic JSON schemas, and `pipeline_summary.json`.
   - `pipeline.py`: CLI (`python pipeline.py --input <csv> --output <dir>`).
   - `api.py`: FastAPI REST endpoints (`/health`, `/profile`, `/clean`, `/validate`, `/run-pipeline`).
   - Packaging & Automation: `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `dvc.yaml`, and `.gitattributes` (Git LFS).
