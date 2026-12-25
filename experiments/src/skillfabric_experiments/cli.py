"""Download, inspect, rerun and verify the AAAI-27 experiments."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from skillfabric_experiments.core.values import require_safe_component
from skillfabric_experiments.paper import EXPERIMENTS
from skillfabric_experiments.paths import ARTIFACTS_ROOT, DEFAULT_ENV_FILE, OUTPUT_ROOT
from skillfabric_experiments.release import download
from skillfabric_experiments.report import Report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skillfabric-repro",
        description="Download SkillFabric paper artifacts and reproduce the paper.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download and verify paper artifacts")
    download.add_argument("--artifact-root", type=Path, default=ARTIFACTS_ROOT)
    download.add_argument(
        "--revision", default="main", help="HF branch, tag or commit (default: main)"
    )
    download.set_defaults(handler=_download)

    for name, help_text in (
        ("report", "recompute metrics from terminal records"),
        ("verify", "check experiment records and compare recomputed metrics with saved reports"),
    ):
        check = commands.add_parser(name, help=help_text)
        check.add_argument("experiment", choices=(*EXPERIMENTS, "all"), nargs="?", default="all")
        check.add_argument("--artifact-root", type=Path, default=ARTIFACTS_ROOT)
        check.add_argument("--runs-root", type=Path, help="use a new batch's runs/ directory")
        check.set_defaults(handler=_report)

    run = commands.add_parser("run", help="plan or rerun a benchmark, analysis or the full paper")
    run.add_argument("experiment", choices=(*EXPERIMENTS, "all"))
    run.add_argument("--artifact-root", type=Path, default=ARTIFACTS_ROOT)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--retry-ablation-infrastructure",
        action="store_true",
        help="archive and retry ablation infrastructure failures on resume",
    )
    run.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    run.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    run.add_argument("--run-id")
    run.set_defaults(handler=_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        payload = args.handler(args)
    except Exception as exc:  # noqa: BLE001 - stable command boundary.
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "ok": False,
                    "error": type(exc).__name__,
                    "message": str(exc),
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _report(args: argparse.Namespace) -> dict:
    root = args.artifact_root.expanduser().resolve()
    runs = args.runs_root.expanduser().resolve() if args.runs_root else root / "runs"
    selected = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    report = Report(root, runs, verify=args.command == "verify")
    metrics = report.compute(selected)
    if report.verify:
        return {"ok": True, "verified_reports": report.checked}
    return {"ok": True, "results": metrics}


def _download(args: argparse.Namespace) -> dict:
    return download(args.artifact_root.expanduser().absolute(), revision=args.revision)


def _run(args: argparse.Namespace) -> dict:
    from skillfabric_experiments.batch import Batch, launch

    if args.retry_ablation_infrastructure and (
        not args.resume or args.experiment not in ("ablation", "all")
    ):
        raise ValueError(
            "--retry-ablation-infrastructure requires run ablation or all with --resume"
        )
    if args.resume and not args.run_id:
        raise ValueError("--resume requires --run-id")
    name = require_safe_component(
        args.run_id or datetime.now(UTC).strftime("repro-%Y%m%d-%H%M%S"), "run-id"
    )
    batch = Batch(
        args.artifact_root.expanduser().resolve(),
        args.output_root.expanduser().resolve() / name,
        args.env_file.expanduser().resolve(),
        retry_infrastructure=args.retry_ablation_infrastructure,
    )
    selected = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    return launch(batch, selected, dry_run=args.dry_run, resume=args.resume)
