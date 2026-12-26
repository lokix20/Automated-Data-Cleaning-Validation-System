"""FastAPI REST API & Web Output Dashboard for the Automated Data Cleaning & Validation System."""

from __future__ import annotations

import json
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pandas.errors import EmptyDataError, ParserError

from src.common.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB upload cap

app = FastAPI(
    title="Automated Data Cleaning & Validation System",
    version="1.0.0",
    description="Backend Data Gatekeeper API & Web Dashboard for Profiling, Cleaning, and AI Validation.",
)


@app.middleware("http")
async def add_observability_headers(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except HTTPException:
        raise
    except (EmptyDataError, ParserError, UnicodeDecodeError) as exc:
        return JSONResponse(
            status_code=422,
            content={"detail": f"Invalid or empty CSV file: {exc}", "request_id": request_id},
        )
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_latest_bundle(results_dir: Path = DEFAULT_RESULTS_DIR) -> Dict[str, Any]:
    summary = _read_json_safe(results_dir / "pipeline_summary.json")
    profiling = _read_json_safe(results_dir / "profiling_report.json")
    cleaning = _read_json_safe(results_dir / "cleaning_log.json")
    validation = _read_json_safe(results_dir / "validation_report.json")

    preview_rows = []
    preview_cols = []
    cleaned_csv = results_dir / "cleaned_data.csv"
    if cleaned_csv.exists():
        df_clean = pd.read_csv(cleaned_csv).head(15)
        preview_cols = list(df_clean.columns)
        preview_rows = df_clean.fillna("").to_dict(orient="records")

    plots = {}
    plot_candidates = {
        "missing_heatmap": results_dir / "plots" / "profiling" / "missing_heatmap.png",
        "outlier_distribution": results_dir / "plots" / "profiling" / "outlier_distribution.png",
        "correlation_heatmap": results_dir / "plots" / "profiling" / "correlation_heatmap.png",
        "roc_curves": results_dir / "plots" / "validation" / "roc_curves.png",
        "confusion_matrices": results_dir / "plots" / "validation" / "confusion_matrices.png",
    }
    for key, p in plot_candidates.items():
        if p.exists():
            rel = p.relative_to(results_dir).as_posix()
            plots[key] = f"/results-file/{rel}"

    return {
        "has_results": bool(summary or validation),
        "summary": summary,
        "profiling_report": profiling,
        "cleaning_log": cleaning,
        "validation_report": validation,
        "preview_columns": preview_cols,
        "preview_rows": preview_rows,
        "plots": plots,
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Data Gatekeeper — Automated Cleaning & Validation Output</title>
  <style>
    :root {
      --bg: #0b1120;
      --panel: #111827;
      --panel-2: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, #0f172a, #1e293b);
      border-bottom: 1px solid var(--border);
      padding: 20px 32px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    header h1 { margin: 0; font-size: 1.35rem; }
    header p { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
    .header-actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .btn {
      background: var(--accent);
      color: #082f49;
      border: none;
      padding: 8px 14px;
      border-radius: 8px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      font-size: 0.85rem;
    }
    .btn.secondary {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
    }
    main { max-width: 1360px; margin: 0 auto; padding: 24px 28px 60px; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }
    .kpi-label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 1.75rem; font-weight: 700; margin-top: 6px; }
    .kpi-sub { font-size: 0.82rem; color: var(--muted); margin-top: 4px; }
    .badge {
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 0.95rem;
    }
    .badge.PASS { background: rgba(34,197,94,0.18); color: var(--green); border: 1px solid rgba(34,197,94,0.4); }
    .badge.WARN { background: rgba(245,158,11,0.18); color: var(--amber); border: 1px solid rgba(245,158,11,0.4); }
    .badge.FAIL { background: rgba(239,68,68,0.18); color: var(--red); border: 1px solid rgba(239,68,68,0.4); }
    .badge.LOW { background: rgba(56,189,248,0.15); color: var(--accent); font-size: 0.75rem; padding: 2px 8px; }
    .badge.MEDIUM { background: rgba(245,158,11,0.15); color: var(--amber); font-size: 0.75rem; padding: 2px 8px; }
    .badge.HIGH, .badge.CRITICAL { background: rgba(239,68,68,0.18); color: var(--red); font-size: 0.75rem; padding: 2px 8px; }
    .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 20px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
    .tab-btn {
      background: var(--panel);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 8px 16px;
      border-radius: 8px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.88rem;
    }
    .tab-btn.active { background: var(--accent); color: #082f49; border-color: var(--accent); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; margin-bottom: 20px; }
    .plot-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }
    .plot-card img { width: 100%; border-radius: 8px; background: #fff; margin-top: 10px; }
    h2 { font-size: 1.05rem; margin: 0 0 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; background: rgba(30,41,59,0.5); position: sticky; top: 0; }
    .table-wrap { overflow-x: auto; max-height: 420px; overflow-y: auto; }
    .pill { display: inline-block; background: var(--panel-2); border: 1px solid var(--border); padding: 2px 8px; border-radius: 6px; margin: 2px; font-size: 0.78rem; }
    .bar-row { margin-bottom: 10px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 0.84rem; margin-bottom: 4px; }
    .bar-track { height: 8px; background: var(--panel-2); border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #22c55e); }
    .upload-box { border: 2px dashed var(--border); border-radius: 12px; padding: 24px; text-align: center; background: rgba(30,41,59,0.35); }
    #upload-status { margin-top: 12px; font-size: 0.9rem; color: var(--accent); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Automated Data Cleaning &amp; Validation System</h1>
      <p>Module 1–4 Backend Data Gatekeeper · Profiling, ML Cleaning, AI Anomaly Detection &amp; Quality Audit</p>
    </div>
    <div class="header-actions">
      <a class="btn secondary" href="/results-file/cleaned_data.csv" download>Download cleaned_data.csv</a>
      <a class="btn secondary" href="/latest-results" target="_blank">Raw JSON API</a>
      <a class="btn" href="/docs" target="_blank">Swagger /docs</a>
    </div>
  </header>

  <main>
    <div id="kpis" class="kpi-grid"></div>

    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('overview', this)">Overview &amp; Quality</button>
      <button class="tab-btn" onclick="switchTab('profiling', this)">Module 1: Profiling &amp; Heatmaps</button>
      <button class="tab-btn" onclick="switchTab('cleaning', this)">Module 2: Cleaning &amp; Data</button>
      <button class="tab-btn" onclick="switchTab('validation', this)">Module 3: AI Validation &amp; ROC</button>
      <button class="tab-btn" onclick="switchTab('upload', this)">Run on New CSV</button>
    </div>

    <section id="tab-overview" class="tab-panel active"></section>
    <section id="tab-profiling" class="tab-panel"></section>
    <section id="tab-cleaning" class="tab-panel"></section>
    <section id="tab-validation" class="tab-panel"></section>
    <section id="tab-upload" class="tab-panel">
      <div class="card">
        <h2>Run Pipeline on Any CSV Dataset</h2>
        <div class="upload-box">
          <input type="file" id="csv-input" accept=".csv" />
          <button class="btn" onclick="runUpload()">Upload &amp; Run Gatekeeper</button>
          <div id="upload-status"></div>
        </div>
      </div>
    </section>
  </main>

  <script>
    let DATA = __INITIAL_DATA__;

    function switchTab(name, btn) {
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      if (btn) btn.classList.add('active');
    }

    function esc(v) {
      if (v === null || v === undefined) return '';
      return String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    }

    function renderAll() {
      const s = DATA.summary || {};
      const p = DATA.profiling_report || {};
      const c = DATA.cleaning_log || {};
      const v = DATA.validation_report || {};

      if (!DATA.has_results) {
        document.getElementById('kpis').innerHTML = '<div class="card">No pipeline results found yet. Upload a CSV in "Run on New CSV" or run pipeline.py.</div>';
        return;
      }

      const status = v.gatekeeper_status || s.gatekeeper_status || 'N/A';
      const health = v.overall_health_score ?? s.overall_health_score ?? 0;
      const qb = (c.quality_before && c.quality_before.overall_score) ?? s.quality_before ?? 0;
      const qa = (c.quality_after && c.quality_after.overall_score) ?? s.quality_after ?? 0;
      const qd = c.quality_delta ?? s.quality_delta ?? 0;

      document.getElementById('kpis').innerHTML = `
        <div class="card">
          <div class="kpi-label">Gatekeeper Status</div>
          <div class="kpi-value"><span class="badge ${esc(status)}">${esc(status)}</span></div>
          <div class="kpi-sub">Dataset: ${esc(v.dataset_name || p.dataset_name || 'dataset')}</div>
        </div>
        <div class="card">
          <div class="kpi-label">Overall Health Score</div>
          <div class="kpi-value">${Number(health).toFixed(2)} <span style="font-size:1rem;color:var(--muted)">/ 100</span></div>
          <div class="kpi-sub">Error: ${v.error_severity_score ?? '-'} | Anomaly: ${v.anomaly_severity_score ?? '-'}</div>
        </div>
        <div class="card">
          <div class="kpi-label">Data Quality Score</div>
          <div class="kpi-value">${Number(qb).toFixed(1)} &rarr; ${Number(qa).toFixed(1)}</div>
          <div class="kpi-sub" style="color:var(--green)">Delta: +${Number(qd).toFixed(2)} pts</div>
        </div>
        <div class="card">
          <div class="kpi-label">Records &amp; Features</div>
          <div class="kpi-value">${c.input_rows ?? p.rows ?? '-'} &rarr; ${c.output_rows ?? v.rows_evaluated ?? '-'}</div>
          <div class="kpi-sub">${c.input_columns ?? p.columns ?? '-'} raw cols &rarr; ${c.output_columns ?? v.columns_evaluated ?? '-'} clean cols</div>
        </div>
        <div class="card">
          <div class="kpi-label">Imputer &amp; PII</div>
          <div class="kpi-value" style="font-size:1.3rem">${esc(c.selected_imputation_strategy || 'N/A')}</div>
          <div class="kpi-sub">PII cols: ${(p.pii_columns || []).map(x => '<span class="pill">'+esc(x)+'</span>').join('')}</div>
        </div>
      `;

      // Overview tab
      const qBefore = c.quality_before || {};
      const qAfter = c.quality_after || {};
      const dims = ['completeness', 'uniqueness', 'validity', 'consistency'];
      const barsHtml = dims.map(d => `
        <div class="bar-row">
          <div class="bar-head"><span>${d.toUpperCase()}</span><span>${qBefore[d] ?? 0}% &rarr; <strong>${qAfter[d] ?? 0}%</strong></span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${qAfter[d] ?? 0}%"></div></div>
        </div>
      `).join('');

      const bench = (c.imputation_benchmark && c.imputation_benchmark.normalized_rmse_by_strategy) || {};
      const benchRows = Object.entries(bench).map(([k, val]) => `<tr><td>${esc(k)}</td><td>${val}</td><td>${k === c.selected_imputation_strategy ? '<strong>Selected</strong>' : ''}</td></tr>`).join('');

      document.getElementById('tab-overview').innerHTML = `
        <div class="grid-2">
          <div class="card"><h2>Data Quality Dimensions (Before &rarr; After)</h2>${barsHtml}</div>
          <div class="card">
            <h2>ML Imputation Auto-Benchmark (10% Holdout RMSE)</h2>
            <table><thead><tr><th>Strategy</th><th>Normalized RMSE</th><th>Status</th></tr></thead><tbody>${benchRows || '<tr><td colspan="3">Explicit strategy used</td></tr>'}</tbody></table>
          </div>
        </div>
        <div class="card">
          <h2>Profiling Alerts (${(p.alerts || []).length})</h2>
          <div class="table-wrap">
            <table><thead><tr><th>Severity</th><th>Column</th><th>Rule</th><th>Message</th></tr></thead>
            <tbody>${(p.alerts || []).map(a => `<tr><td><span class="badge ${esc(a.severity)}">${esc(a.severity)}</span></td><td>${esc(a.column || 'Dataset')}</td><td>${esc(a.rule)}</td><td>${esc(a.message)}</td></tr>`).join('')}</tbody></table>
          </div>
        </div>
      `;

      // Profiling tab
      const profCols = (p.column_profiles || []).map(cp => `
        <tr>
          <td><strong>${esc(cp.name)}</strong></td>
          <td>${esc(cp.inferred_type)}</td>
          <td>${esc(cp.semantic_type)}</td>
          <td>${cp.pii ? '<span class="badge HIGH">PII</span>' : 'No'}</td>
          <td>${cp.missing_count} (${cp.missing_pct}%)</td>
          <td>${cp.unique_count}</td>
          <td>${cp.outlier_count_iqr}</td>
          <td>${esc((cp.format_anomalies || []).join('; ') || 'Clean')}</td>
        </tr>
      `).join('');

      const profPlots = ['missing_heatmap', 'outlier_distribution', 'correlation_heatmap']
        .filter(k => DATA.plots && DATA.plots[k])
        .map(k => `<div class="card plot-card"><h2>${esc(k.replace('_', ' ').toUpperCase())}</h2><img src="${DATA.plots[k]}" alt="${esc(k)}" /></div>`).join('');

      document.getElementById('tab-profiling').innerHTML = `
        <div class="card" style="margin-bottom:20px">
          <h2>Column Profiles (${(p.column_profiles || []).length})</h2>
          <div class="table-wrap">
            <table><thead><tr><th>Column</th><th>Type</th><th>Semantic</th><th>PII</th><th>Missing</th><th>Unique</th><th>IQR Outliers</th><th>Format Anomalies</th></tr></thead><tbody>${profCols}</tbody></table>
          </div>
        </div>
        <div class="plot-grid">${profPlots}</div>
      `;

      // Cleaning tab
      const stepRows = (c.steps || []).map(st => `
        <tr><td>${esc(st.step)}</td><td>${esc(st.column || '-')}</td><td>${esc(st.action)}</td><td>${st.records_affected}</td></tr>
      `).join('');
      const prevHead = (DATA.preview_columns || []).map(col => `<th>${esc(col)}</th>`).join('');
      const prevBody = (DATA.preview_rows || []).map(row => `<tr>${(DATA.preview_columns || []).map(col => `<td>${esc(row[col])}</td>`).join('')}</tr>`).join('');

      document.getElementById('tab-cleaning').innerHTML = `
        <div class="card" style="margin-bottom:20px">
          <h2>Cleaning Transformation Audit Log (${(c.steps || []).length} steps)</h2>
          <div class="table-wrap">
            <table><thead><tr><th>Step</th><th>Column</th><th>Action</th><th>Records Affected</th></tr></thead><tbody>${stepRows}</tbody></table>
          </div>
        </div>
        <div class="card">
          <h2>Cleaned Dataset Preview (First ${DATA.preview_rows.length} Rows)</h2>
          <div class="table-wrap"><table><thead><tr>${prevHead}</tr></thead><tbody>${prevBody}</tbody></table></div>
        </div>
      `;

      // Validation tab
      const ruleRows = (v.rule_violations || []).map(rv => `
        <tr><td><span class="badge ${esc(rv.severity)}">${esc(rv.severity)}</span></td><td>${esc(rv.column || '-')}</td><td>${esc(rv.rule_name)}</td><td>${rv.violation_count} (${rv.violation_pct}%)</td><td>${esc(rv.message)}</td></tr>
      `).join('');
      const nlpRows = (v.nlp_classifications || []).map(n => `
        <tr><td>${esc(n.column)}</td><td>${esc(n.header_predicted_type)}</td><td>${esc(n.value_inferred_type)}</td><td>${(n.confidence * 100).toFixed(1)}%</td><td>${n.is_mislabeled ? '<span class="badge CRITICAL">Mislabeled</span>' : 'OK'}</td></tr>
      `).join('');
      const anomRows = (v.anomaly_detection || []).map(a => `
        <tr><td><strong>${esc(a.model_name)}</strong></td><td>${a.flagged_count} (${a.flagged_pct}%)</td><td>${a.threshold ?? 'Auto'}</td></tr>
      `).join('');
      const evalRows = (v.evaluation_metrics || []).map(m => `
        <tr><td><strong>${esc(m.model_name)}</strong></td><td>${m.precision}</td><td>${m.recall}</td><td>${m.f1_score}</td><td>${m.roc_auc ?? '-'}</td></tr>
      `).join('');
      const valPlots = ['roc_curves', 'confusion_matrices']
        .filter(k => DATA.plots && DATA.plots[k])
        .map(k => `<div class="card plot-card"><h2>${esc(k.replace('_', ' ').toUpperCase())}</h2><img src="${DATA.plots[k]}" alt="${esc(k)}" /></div>`).join('');

      document.getElementById('tab-validation').innerHTML = `
        <div class="grid-2">
          <div class="card">
            <h2>Rule Violations (${(v.rule_violations || []).length})</h2>
            <div class="table-wrap"><table><thead><tr><th>Severity</th><th>Column</th><th>Rule</th><th>Count</th><th>Message</th></tr></thead><tbody>${ruleRows || '<tr><td colspan="5">No violations</td></tr>'}</tbody></table></div>
          </div>
          <div class="card">
            <h2>AI Anomaly Detection &amp; Model Evaluation</h2>
            <table><thead><tr><th>Detector</th><th>Flagged</th><th>Threshold</th></tr></thead><tbody>${anomRows}</tbody></table>
            <h2 style="margin-top:18px">Benchmark Evaluation Metrics</h2>
            <table><thead><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr></thead><tbody>${evalRows}</tbody></table>
          </div>
        </div>
        <div class="card" style="margin-bottom:20px">
          <h2>NLP Column Semantic Classification</h2>
          <div class="table-wrap"><table><thead><tr><th>Column</th><th>Header Prediction</th><th>Value Inference</th><th>Confidence</th><th>Status</th></tr></thead><tbody>${nlpRows}</tbody></table></div>
        </div>
        <div class="plot-grid">${valPlots}</div>
      `;
    }

    async function runUpload() {
      const inp = document.getElementById('csv-input');
      const statusEl = document.getElementById('upload-status');
      if (!inp.files.length) {
        statusEl.textContent = 'Please select a CSV file first.';
        return;
      }
      statusEl.textContent = 'Running Profiling -> Cleaning -> AI Validation...';
      const fd = new FormData();
      fd.append('file', inp.files[0]);
      try {
        const res = await fetch('/run-pipeline', { method: 'POST', body: fd });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const json = await res.json();
        DATA = {
          has_results: true,
          summary: {
            gatekeeper_status: json.gatekeeper_status,
            overall_health_score: json.overall_health_score,
            quality_before: json.quality_before,
            quality_after: json.quality_after,
            quality_delta: json.quality_delta,
          },
          profiling_report: json.profiling_report,
          cleaning_log: json.cleaning_log,
          validation_report: json.validation_report,
          preview_columns: json.preview_columns || [],
          preview_rows: json.preview_rows || [],
          plots: {},
        };
        renderAll();
        switchTab('overview', document.querySelector('.tab-btn'));
        statusEl.textContent = 'Completed!';
      } catch (err) {
        statusEl.textContent = 'Error: ' + err.message;
      }
    }

    renderAll();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def web_dashboard() -> HTMLResponse:
    bundle = _load_latest_bundle()
    safe_json = json.dumps(bundle).replace("</", "<\\/")
    html = DASHBOARD_HTML.replace("__INITIAL_DATA__", safe_json)
    return HTMLResponse(content=html)


@app.get("/latest-results")
def latest_results() -> Dict[str, Any]:
    return _load_latest_bundle()


@app.get("/results-file/{file_path:path}")
def serve_result_file(file_path: str) -> FileResponse:
    base = DEFAULT_RESULTS_DIR.resolve()
    target = (base / file_path).resolve()
    if not target.is_relative_to(base) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Result file not found.")
    return FileResponse(target)


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "data-gatekeeper"}


@app.get("/ready")
def readiness_check() -> Dict[str, Any]:
    cfg = load_config()
    return {
        "status": "ready",
        "pipeline_version": cfg.pipeline.version,
        "results_dir_exists": DEFAULT_RESULTS_DIR.exists(),
    }


def _save_upload(upload: UploadFile, dest_dir: Path) -> Path:
    filename = upload.filename or "dataset.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    raw_bytes = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded CSV exceeds 50 MB size limit.")
    if not raw_bytes.strip():
        raise HTTPException(status_code=422, detail="Uploaded CSV file is empty.")
    target = dest_dir / Path(filename).name
    target.write_bytes(raw_bytes)
    return target


@app.post("/profile")
def api_profile(file: UploadFile = File(...)) -> Dict[str, Any]:
    from src.module1_profiling.profiler import profile_dataset

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = _save_upload(file, tmp_path)
        report = profile_dataset(csv_path, output_dir=tmp_path, generate_plots=False)
        return report.model_dump(mode="json")


@app.post("/clean")
def api_clean(file: UploadFile = File(...)) -> Dict[str, Any]:
    from src.module2_cleaning.cleaner import clean_dataset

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
    from src.module3_validation.validator import validate_dataset

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = _save_upload(file, tmp_path)
        report = validate_dataset(csv_path, output_dir=tmp_path, generate_plots=False)
        return report.model_dump(mode="json")


@app.post("/run-pipeline")
def api_run_pipeline(file: UploadFile = File(...)) -> Dict[str, Any]:
    from src.module4_pipeline.orchestrator import PipelineOrchestrator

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
            "preview_columns": list(result.cleaned_dataframe.columns),
            "preview_rows": result.cleaned_dataframe.head(15).fillna("").to_dict(orient="records"),
            "profiling_report": result.profiling_report.model_dump(mode="json"),
            "cleaning_log": result.cleaning_log.model_dump(mode="json"),
            "validation_report": result.validation_report.model_dump(mode="json"),
        }
