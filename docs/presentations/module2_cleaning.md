# Module 2 Presentation — Advanced Data Cleaning & Transformation Pipeline

## Slide 1: Goal
- Automatically remediate profiling findings while preserving domain integrity and quantifying quality improvement.

## Slide 2: Pipeline Stages (`src/module2_cleaning/`)
1. **Schema Inference (`schema_inference.py`)**: Infers expected types, domain/IQR ranges, syntax formats, and canonical category sets.
2. **Deduplication & Normalization (`normalizer.py`)**:
   - Exact deduplication + blocked fuzzy record matching (`difflib.SequenceMatcher`).
   - Alias & majority-case standardization (`Fin.` → `Finance`, `Engg` → `Engineering`, `HR` → `Human Resources`).
   - Phone recovery (`-7841651689` → `7841651689`), ISO-8601 date standardization (`YYYY-MM-DD`), invalid format quarantine, and `termination_date >= hire_date` enforcement.
3. **ML Imputation & Auto-Benchmarking (`imputers.py`)**:
   - Four strategies: `StatisticalImputer`, `KNNMLImputer`, `RegressionImputer` (Ridge), and `IterativeMLImputer` (MICE with `BayesianRidge`).
   - `auto` mode masks 10% of observed numeric values, evaluates normalized RMSE across all 4 strategies, and selects the best performer.
4. **Transformation & Scoring (`transformer.py`, `quality_scorer.py`)**:
   - Extracts `tenure_days` and `is_active`, produces scaled/one-hot `transformed_features.csv`, and scores Completeness, Uniqueness, Validity, and Consistency before vs. after cleaning.

## Slide 3: Outputs
- `cleaned_data.csv` — Standardized, deduplicated, imputed dataset.
- `transformed_features.csv` — ML-ready scaled/encoded feature matrix.
- `cleaning_log.json` — Full audit trail, imputer benchmark, and quality delta.
