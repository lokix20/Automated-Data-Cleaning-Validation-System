# Module 4 Final Presentation — Production Data Gatekeeper

## Slide 1: End-to-End Solution
- **One command** runs Profiling → Cleaning → AI Validation:
  ```bash
  python pipeline.py --input data/hr_dataset.csv --output results/ --export-schemas
  ```
- **Supported Users**: Analytics, Data Science, Engineering, Operations, and Compliance.

## Slide 2: Production Engineering Highlights
- **Configurable**: YAML-driven rules, imputation strategy, anomaly thresholds, and gatekeeper limits (`config/pipeline_config.yaml`).
- **Observable**: Structured `INFO`/`WARNING`/`ERROR` logs (`results/logs/pipeline.log`) and full JSON audit trails (`pipeline_summary.json`).
- **Typed Contracts**: Pydantic models & exported JSON Schemas (`docs/schemas/`).
- **Containerized & Automated**: `Dockerfile`, `docker-compose.yml` (CLI + FastAPI `/run-pipeline`), GitHub Actions CI (`.github/workflows/ci.yml`), and DVC + Git LFS versioning (`dvc.yaml`, `.gitattributes`).

## Slide 3: Live Demo Flow
1. Run CLI on raw `data/hr_dataset.csv`.
2. Inspect `profiling_report.json` & heatmaps (PII + anomalies flagged).
3. Inspect `cleaning_log.json` & `cleaned_data.csv` (15 duplicates removed, formats normalized, ML imputation benchmarked, quality score delta).
4. Inspect `validation_report.json` & `roc_curves.png` (3-model anomaly consensus, NLP column check, drift check, health score & `PASS` verdict).
5. Run `pytest` automated verification suite.
