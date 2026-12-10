"""Sprint 1-compatible entry point plus end-to-end pipeline execution."""

import json
import pandas as pd

from pii_detector import detect_pii
from schema_generator import create_column_schema
from src.module4_pipeline.orchestrator import run_pipeline
from type_inference import infer_column_type


def generate_legacy_schema(input_csv: str = "data/hr_dataset.csv", output_json: str = "schema.json") -> dict:
    df = pd.read_csv(input_csv)
    schema = {
        "dataset_name": "HR Employee Dataset",
        "rows": len(df),
        "columns": len(df.columns),
        "fields": [],
    }
    for column in df.columns:
        semantic_type = infer_column_type(column, df[column])
        pii = detect_pii(column, semantic_type, df[column])
        schema["fields"].append(create_column_schema(column, semantic_type, pii))

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(schema, file, indent=4)
    return schema


if __name__ == "__main__":
    generate_legacy_schema()
    result = run_pipeline("data/hr_dataset.csv", "results/", export_schemas=True)
    print(
        f"Pipeline complete -> status={result.validation_report.gatekeeper_status}, "
        f"health={result.validation_report.overall_health_score:.2f}"
    )
