"""FastAPI REST API exposing Profiling, Cleaning, Validation, and End-to-End Pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.common.config import load_config
from src.module1_profiling.profiler import profile_dataset
from src.module2_cleaning.cleaner import clean_dataset
from src.module3_validation.validator import validate_dataset
from src.module4_pipeline.orchestrator import PipelineOrchestrator

app = FastAPI(
    title="Automated Data Cleaning & Validation System",
    version="1.0.0",
    description="Backend Data Gatekeeper API for Profiling, Cleaning, and AI Validation.",
)


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "data-gatekeeper"}


def _save_upload(upload: UploadFile, dest_dir: Path) -> Path:
    filename = upload.filename or "dataset.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    target = dest_dir / Path(filename).name
    target.write_bytes(upload.file.read())
    return target


@app.post("/profile")
def api_profile(file: UploadFile = File(...)) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = _save_upload(file, tmp_path)
        report = profile_dataset(csv_path, output_dir=tmp_path, generate_plots=False)
        return report.model_dump(mode="json")


@app.post("/clean")
def api_clean(file: UploadFile = File(...)) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = _save_upload(file, tmp_path)
        cleaned_df, log = clean_dataset(csv_path, output_dir=tmp_path)
        return {
            "cleaning_log": log.model_dump(mode="json"),
            "preview_rows": cleaned_df.head(5).fillna("").to_dict(orient="records"),
        }


@app.post("/validate")
def api_validate(file: UploadFile = File(...)) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = _save_upload(file, tmp_path)
        report = validate_dataset(csv_path, output_dir=tmp_path, generate_plots=False)
        return report.model_dump(mode="json")


@app.post("/run-pipeline")
def api_run_pipeline(file: UploadFile = File(...)) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = _save_upload(file, tmp_path)
        out_dir = tmp_path / "results"
        cfg = load_config()
        result = PipelineOrchestrator(cfg).run(
            input_path=csv_path,
            output_dir=out_dir,
            generate_plots=False,
        )
        return {
            "gatekeeper_status": result.validation_report.gatekeeper_status,
            "overall_health_score": result.validation_report.overall_health_score,
            "quality_before": result.cleaning_log.quality_before.overall_score,
            "quality_after": result.cleaning_log.quality_after.overall_score,
            "quality_delta": result.cleaning_log.quality_delta,
            "profiling_report": result.profiling_report.model_dump(mode="json"),
            "cleaning_log": result.cleaning_log.model_dump(mode="json"),
            "validation_report": result.validation_report.model_dump(mode="json"),
        }
