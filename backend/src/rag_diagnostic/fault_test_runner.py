"""Run or replay the technical mechanism benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_diagnostic.config import DiagnosticConfig
from rag_diagnostic.judge_logging import judge_io_logging
from rag_diagnostic.mechanism_benchmark import (
    DEFAULT_REQUEST_INTERVAL_SECONDS,
    run_mechanism_suite,
)
from rag_diagnostic.mechanisms import MECHANISM_STAGE


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fault-test-runner", description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="Diagnostic judge settings JSON")
    case_source = parser.add_mutually_exclusive_group()
    case_source.add_argument("--cases", type=Path, help="Use a custom YAML case manifest")
    case_source.add_argument(
        "--replay-dir", type=Path, help="Re-score saved traces without generation"
    )
    parser.add_argument(
        "--request-interval-seconds",
        type=float,
        default=DEFAULT_REQUEST_INTERVAL_SECONDS,
        help="Minimum seconds between Gemini attempts (default: %(default)s)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume a failed benchmark run")
    parser.add_argument(
        "--log-llm",
        action="store_true",
        help="Print Gemini judge input and raw output to stderr, including cached replies",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write mechanism traces and labels without inference",
    )
    parser.add_argument(
        "--mechanism",
        action="append",
        choices=list(MECHANISM_STAGE),
        help="Run only this mechanism (repeatable)",
    )
    args = parser.parse_args(argv)

    with judge_io_logging(args.log_llm):
        return _execute_benchmark(args)


def _execute_benchmark(args):
    try:
        report = run_mechanism_suite(
            args.output_dir,
            DiagnosticConfig.from_file(args.config),
            mechanisms=args.mechanism,
            prepare_only=args.prepare_only,
            resume=args.resume,
            replay_dir=args.replay_dir,
            cases_path=args.cases,
            request_interval_seconds=args.request_interval_seconds,
        )
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as error:
        print(f"Benchmark error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    if report["status"] == "prepared":
        print(f"Prepared {report['attempted']} cases: {args.output_dir / 'ground_truth.json'}")
        return
    print(f"Technical cases: {report['attempted']}; errors: {report['errors']}")
    for key in (
        "suite_accuracy",
        "primary_accuracy",
        "stage_accuracy",
        "fault_abstention_rate",
        "mechanism_precision",
        "mechanism_recall",
        "control_accuracy",
    ):
        value = report[key]
        print(f"{key}: {'n/a' if value is None else format(value, '.1%')}")
    print(f"Report: {args.output_dir / 'report.json'}")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
