# Module 3 Presentation — AI Validation, Anomaly Detection & Rule Engine

## Slide 1: Goal
- Provide an intelligent gatekeeper verdict (`PASS` / `WARN` / `FAIL`) combining deterministic rules, NLP semantic verification, deep & statistical anomaly detection, and drift analysis.

## Slide 2: Core Components (`src/module3_validation/`)
1. **Rule-Based Validation (`rule_validator.py`)**: Enforces email, phone, postcode, date, numeric range, categorical vocabulary, uniqueness, and temporal ordering rules with `CRITICAL`/`HIGH`/`MEDIUM`/`LOW` severities.
2. **NLP Column Classifier (`nlp_classifier.py`)**: TF-IDF character n-gram + `LogisticRegression` classifies column headers and compares against pure value inference to catch mislabeled columns and semantic mismatches.
3. **3-Model AI Anomaly Ensemble (`anomaly_detector.py`)**:
   - `IsolationForest`
   - `LocalOutlierFactor`
   - `PyTorch TabularAutoencoder` (MSE reconstruction error)
   - Consensus anomalies flagged when ≥ 2 models agree.
4. **Error & Drift Detection (`error_drift.py`)**: Impossible values, placeholder/shared-PII patterns, plus PSI and Kolmogorov-Smirnov (`ks_2samp`) drift metrics.
5. **Model Evaluation (`evaluator.py`)**: Benchmarks Precision, Recall, F1, ROC-AUC, Confusion Matrices, and plots `roc_curves.png` and `confusion_matrices.png`.

## Slide 3: Output
- `validation_report.json` with overall dataset health score (0–100) and gatekeeper decision.
