"""Unit and integration tests for Module 2: Cleaning & Transformation Pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import PipelineConfig
from src.module2_cleaning import (
    IterativeMLImputer,
    KNNMLImputer,
    RegressionImputer,
    StatisticalImputer,
    clean_dataset,
)
from src.module2_cleaning.normalizer import remove_exact_and_fuzzy_duplicates


def test_all_imputers_handle_missing_values():
    df_num = pd.DataFrame(
        {
            "a": [10.0, 20.0, np.nan, 40.0, 50.0, 60.0],
            "b": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0],
        }
    )
    for imputer in [StatisticalImputer(), KNNMLImputer(n_neighbors=2), RegressionImputer(), IterativeMLImputer()]:
        out = imputer.fit_transform(df_num)
        assert not out.isna().any().any()
        assert out.shape == df_num.shape


def test_fuzzy_duplicate_removal():
    df = pd.DataFrame(
        {
            "employee_id": ["EMP001", "EMP001", "EMP002"],
            "name": ["Alice Johnson", "Alice Jonson", "Bob Smith"],
            "city": ["Mumbai", "Mumbai", "Delhi"],
        }
    )
    deduped, stats = remove_exact_and_fuzzy_duplicates(df, similarity_threshold=0.88)
    assert len(deduped) == 2
    assert stats["fuzzy_duplicates_removed"] == 1


def test_clean_hr_dataset_end_to_end(tmp_path: Path):
    cleaned_df, log = clean_dataset("data/hr_dataset.csv", output_dir=tmp_path)

    assert (tmp_path / "cleaned_data.csv").exists()
    assert (tmp_path / "cleaning_log.json").exists()
    assert (tmp_path / "transformed_features.csv").exists()

    # Exact duplicates removed without falsely dropping distinct employees
    assert log.duplicates_removed["exact_duplicates_removed"] == 15
    assert len(cleaned_df) == 1000
    assert cleaned_df.duplicated().sum() == 0

    # Department standardized & imputed
    assert cleaned_df["department"].isna().sum() == 0
    assert set(cleaned_df["department"].unique()).issubset(
        {"Human Resources", "Finance", "Engineering", "Operations", "Marketing", "Sales"}
    )

    # Numeric ranges respected
    assert (cleaned_df["absenteeism_days"] >= 0).all()
    assert ((cleaned_df["performance_score"] >= 1.0) & (cleaned_df["performance_score"] <= 5.0)).all()
    assert cleaned_df["salary"].isna().sum() == 0

    # Temporal consistency restored
    hd = pd.to_datetime(cleaned_df["hire_date"])
    td = pd.to_datetime(cleaned_df["termination_date"].dropna())
    both = hd.loc[td.index]
    assert (td >= both).all()

    # Quality score improved
    assert log.quality_after.overall_score > log.quality_before.overall_score
    assert log.quality_delta > 0


def test_clean_explicit_knn_strategy(tmp_path: Path):
    cfg = PipelineConfig()
    cfg.cleaning.imputation_strategy = "knn"
    cfg.cleaning.extract_features = False
    df = pd.DataFrame(
        {
            "id": ["A1", "A2", "A3", "A4", "A5"],
            "score": [10.0, 20.0, np.nan, 40.0, 50.0],
            "hours": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    cleaned, log = clean_dataset(df, output_dir=tmp_path, config=cfg, dataset_name="tiny")
    assert log.selected_imputation_strategy == "knn"
    assert not cleaned["score"].isna().any()
