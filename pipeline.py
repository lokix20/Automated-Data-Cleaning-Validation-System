"""CLI entry point for the Automated Data Cleaning & Validation System.

Example:
    python pipeline.py --input data/hr_dataset.csv --output results/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.common.config import load_config
from src.module4_pipeline.orchestrator import PipelineOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline.py",
        description="Automated Data Cleaning & Validation System (Profile -> Clean -> Validate)",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to raw input CSV dataset.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Directory where reports, cleaned CSV, plots, and logs will be written.",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=None,
        help="Optional path to YAML pipeline config (defaults to config/pipeline_config.yaml).",
    )
    parser.add_argument(
        "--reference",
        "-r",
        default=None,
        help="Optional path to reference baseline CSV for data drift detection.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Disable generation of PNG profiling and validation charts.",
    )
    parser.add_argument(
        "--export-schemas",
        action="store_true",
        help="Export JSON Schemas for all report artifacts into <output>/schemas/.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status code (2) if gatekeeper status is FAIL.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override configured logging level.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        orchestrator = PipelineOrchestrator(cfg)
        result = orchestrator.run(
            input_path=Path(args.input),
            output_dir=Path(args.output),
            reference_path=Path(args.reference) if args.reference else None,
            generate_plots=False if args.skip_plots else None,
            export_schemas=args.export_schemas,
            log_level=args.log_level,
        )
    except FileNotFoundError as exc:
        print(f"[Data Gatekeeper] Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[Data Gatekeeper] Pipeline failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"[Data Gatekeeper] Status={result.validation_report.gatekeeper_status} | "
        f"Health={result.validation_report.overall_health_score:.2f}/100 | "
        f"Quality={result.cleaning_log.quality_before.overall_score:.2f} -> "
        f"{result.cleaning_log.quality_after.overall_score:.2f} "
        f"({result.cleaning_log.quality_delta:+.2f}) | "
        f"Time={result.duration_seconds:.2f}s | Output={result.output_dir}"
    )

    strict_mode = args.strict or cfg.pipeline.strict_gatekeeper
    if strict_mode and result.validation_report.gatekeeper_status == "FAIL":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
