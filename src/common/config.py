"""Configuration loader and typed settings for the data gatekeeper pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field


class PipelineSettings(BaseModel):
    name: str = "Automated Data Cleaning & Validation System"
    version: str = "1.0.0"
    random_state: int = 42
    generate_plots: bool = True
    strict_gatekeeper: bool = False
    gatekeeper_pass_threshold: float = 75.0
    gatekeeper_warn_threshold: float = 55.0


class ProfilingConfig(BaseModel):
    high_missing_threshold: float = 0.30
    high_cardinality_threshold: float = 0.90
    outlier_iqr_multiplier: float = 1.5
    top_k_values: int = 5
    correlation_method: str = "pearson"
    sample_size_for_type_check: int = 500
    pii_columns_keywords: List[str] = Field(
        default_factory=lambda: [
            "name",
            "full_name",
            "employee_name",
            "first_name",
            "last_name",
            "email",
            "phone",
            "mobile",
            "address",
            "postcode",
            "zip",
            "ssn",
            "pan",
            "aadhaar",
            "dob",
            "birth_date",
        ]
    )


class CleaningConfig(BaseModel):
    drop_exact_duplicates: bool = True
    enable_fuzzy_dedup: bool = True
    fuzzy_similarity_threshold: float = 0.92
    fuzzy_key_columns: List[str] = Field(default_factory=list)
    imputation_strategy: str = "auto"
    knn_neighbors: int = 5
    iterative_max_iter: int = 10
    outlier_handling: str = "clip"
    outlier_iqr_multiplier: float = 3.0
    normalize_dates_format: str = "%Y-%m-%d"
    extract_features: bool = True
    save_transformed_matrix: bool = True
    categorical_aliases: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    domain_ranges: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class ValidationConfig(BaseModel):
    anomaly_contamination: float = 0.05
    lof_neighbors: int = 20
    autoencoder_epochs: int = 30
    autoencoder_hidden_dim: int = 8
    autoencoder_threshold_quantile: float = 0.95
    psi_warn_threshold: float = 0.10
    psi_critical_threshold: float = 0.25
    ks_alpha: float = 0.05
    evaluation_sample_size: int = 400
    nlp_mislabeled_confidence: float = 0.70


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_file: str = "pipeline.log"


class PipelineConfig(BaseModel):
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)
    profiling: ProfilingConfig = Field(default_factory=ProfilingConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(config_path: Optional[str | Path] = None) -> PipelineConfig:
    """Load pipeline configuration from a YAML file, falling back to defaults."""
    if config_path is None:
        default_path = Path(__file__).resolve().parents[2] / "config" / "pipeline_config.yaml"
        if default_path.exists():
            config_path = default_path
        else:
            return PipelineConfig()

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    return PipelineConfig(**raw)
