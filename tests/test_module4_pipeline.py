"""Integration tests for Module 4: Orchestrator, CLI, Schemas, and FastAPI."""

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from src.module4_pipeline.api import app
from src.module4_pipeline.orchestrator import run_pipeline


def test_end_to_end_orchestrator_and_schemas(tmp_path: Path):
    result = run_pipeline(
        input_path="data/hr_dataset.csv",
        output_dir=tmp_path,
        generate_plots=True,
        export_schemas=True,
    )

    assert (tmp_path / "profiling_report.json").exists()
    assert (tmp_path / "cleaned_data.csv").exists()
    assert (tmp_path / "cleaning_log.json").exists()
    assert (tmp_path / "validation_report.json").exists()
    assert (tmp_path / "pipeline_summary.json").exists()
    assert (tmp_path / "logs" / "pipeline.log").exists()
    assert (tmp_path / "schemas" / "profiling_report.schema.json").exists()
    assert (tmp_path / "schemas" / "cleaning_log.schema.json").exists()
    assert (tmp_path / "schemas" / "validation_report.schema.json").exists()

    summary = json.loads((tmp_path / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert summary["gatekeeper_status"] in {"PASS", "WARN"}
    assert summary["quality_after"] > summary["quality_before"]
    assert result.validation_report.rows_evaluated == summary["rows_out"]


def test_cli_execution(tmp_path: Path):
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "pipeline.py",
            "--input",
            "data/hr_dataset.csv",
            "--output",
            str(out_dir),
            "--skip-plots",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[Data Gatekeeper]" in proc.stdout
    assert (out_dir / "cleaned_data.csv").exists()
    assert (out_dir / "validation_report.json").exists()


def test_fastapi_endpoints():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    with open("data/hr_dataset.csv", "rb") as f:
        run_resp = client.post("/run-pipeline", files={"file": ("hr_dataset.csv", f, "text/csv")})
    assert run_resp.status_code == 200
    payload = run_resp.json()
    assert payload["gatekeeper_status"] in {"PASS", "WARN", "FAIL"}
    assert "profiling_report" in payload
    assert "cleaning_log" in payload
    assert "validation_report" in payload
