"""Public Cleaning API for Module 2 -> cleaned_data.csv + cleaning_log.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

from src.common.config import CleaningConfig, PipelineConfig, load_config
from src.common.logging_utils import get_logger
from src.common.schemas import CleaningLog, CleaningStepLog, ProfilingReport
from src.module2_cleaning.imputers import impute_dataframe
from src.module2_cleaning.normalizer import normalize_and_clean_columns, remove_exact_and_fuzzy_duplicates
from src.module2_cleaning.quality_scorer import compute_quality_score
from src.module2_cleaning.schema_inference import infer_expected_schema
from src.module2_cleaning.transformer import build_transformed_matrix, extract_domain_features

logger = get_logger("module2.cleaner")


class DataCleaner:
    """Cleans, imputes, normalizes, transforms, and scores any tabular dataset."""

    def __init__(self, config: Optional[CleaningConfig] = None, random_state: int = 42):
        self.config = config or load_config().cleaning
        self.random_state = random_state

    def clean(
        self,
        data: Union[pd.DataFrame, str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        profiling_report: Optional[ProfilingReport] = None,
        dataset_name: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, CleaningLog]:
        if isinstance(data, (str, Path)):
            path = Path(data)
            df = pd.read_csv(path)
            name = dataset_name or path.stem
        else:
            df = data.copy()
            name = dataset_name or "dataset"

        logger.info("Starting Module 2 cleaning on '%s' (%d rows, %d cols).", name, df.shape[0], df.shape[1])

        inferred_schema = infer_expected_schema(df, self.config, profiling_report)
        quality_before = compute_quality_score(df, inferred_schema)
        steps: List[CleaningStepLog] = []

        # 1. Exact & fuzzy deduplication
        df_dedup, dup_stats = remove_exact_and_fuzzy_duplicates(
            df,
            drop_exact=self.config.drop_exact_duplicates,
            enable_fuzzy=self.config.enable_fuzzy_dedup,
            similarity_threshold=self.config.fuzzy_similarity_threshold,
            key_columns=self.config.fuzzy_key_columns or None,
        )
        total_dups = dup_stats["exact_duplicates_removed"] + dup_stats["fuzzy_duplicates_removed"]
        if total_dups > 0:
            steps.append(
                CleaningStepLog(
                    step="deduplication",
                    column=None,
                    action="Removed exact and fuzzy duplicate rows",
                    records_affected=total_dups,
                    details=dup_stats,
                )
            )

        # 2. Format, string, date, categorical & range cleaning
        df_norm, norm_logs = normalize_and_clean_columns(df_dedup, inferred_schema, self.config)
        for entry in norm_logs:
            steps.append(CleaningStepLog(**entry))

        # 3. Statistical / ML-based missing value imputation
        exclude_num = [s.name for s in inferred_schema if s.semantic_type in {"PHONE", "POSTCODE", "ID"}]
        df_imputed, selected_strategy, benchmark_info, imputed_counts = impute_dataframe(
            df_norm,
            self.config,
            exclude_numeric_cols=exclude_num,
            random_state=self.random_state,
        )
        for col, cnt in imputed_counts.items():
            steps.append(
                CleaningStepLog(
                    step="imputation",
                    column=col,
                    action=f"Imputed missing values using strategy='{selected_strategy}'",
                    records_affected=cnt,
                )
            )

        # Score quality on cleaned schema-aligned columns before derived features
        quality_after = compute_quality_score(df_imputed, inferred_schema)
        quality_delta = round(quality_after.overall_score - quality_before.overall_score, 2)

        # 4. Feature extraction (optional)
        features_extracted: List[str] = []
        df_final = df_imputed
        if self.config.extract_features:
            df_final, features_extracted = extract_domain_features(df_imputed)
            if features_extracted:
                steps.append(
                    CleaningStepLog(
                        step="feature_extraction",
                        column=",".join(features_extracted),
                        action="Extracted engineered features",
                        records_affected=len(df_final),
                        details={"features": features_extracted},
                    )
                )

        artifacts: Dict[str, str] = {}
        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            cleaned_csv = out_path / "cleaned_data.csv"
            df_final.to_csv(cleaned_csv, index=False)
            artifacts["cleaned_data"] = str(cleaned_csv)

            if self.config.save_transformed_matrix:
                transformed = build_transformed_matrix(df_final)
                if not transformed.empty:
                    trans_csv = out_path / "transformed_features.csv"
                    transformed.to_csv(trans_csv, index=False)
                    artifacts["transformed_features"] = str(trans_csv)

            log_file = out_path / "cleaning_log.json"
            artifacts["cleaning_log"] = str(log_file)

        cleaning_log = CleaningLog(
            generated_at=datetime.now(timezone.utc).isoformat(),
            dataset_name=name,
            input_rows=int(df.shape[0]),
            output_rows=int(df_final.shape[0]),
            input_columns=int(df.shape[1]),
            output_columns=int(df_final.shape[1]),
            inferred_schema=inferred_schema,
            imputation_benchmark=benchmark_info,
            selected_imputation_strategy=selected_strategy,
            duplicates_removed=dup_stats,
            features_extracted=features_extracted,
            quality_before=quality_before,
            quality_after=quality_after,
            quality_delta=quality_delta,
            steps=steps,
            artifacts=artifacts,
        )

        if output_dir is not None:
            log_path = Path(output_dir) / "cleaning_log.json"
            log_path.write_text(json.dumps(cleaning_log.model_dump(mode="json"), indent=2), encoding="utf-8")
            logger.info(
                "Cleaning completed: quality %.2f -> %.2f (delta %+.2f). Saved to %s",
                quality_before.overall_score,
                quality_after.overall_score,
                quality_delta,
                log_path,
            )

        return df_final, cleaning_log


def clean_dataset(
    data: Union[pd.DataFrame, str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[PipelineConfig] = None,
    profiling_report: Optional[ProfilingReport] = None,
    dataset_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, CleaningLog]:
    """Convenience function to clean a dataset and return (cleaned_df, CleaningLog)."""
    cfg = config or load_config()
    return DataCleaner(cfg.cleaning, random_state=cfg.pipeline.random_state).clean(
        data=data,
        output_dir=output_dir,
        profiling_report=profiling_report,
        dataset_name=dataset_name,
    )
