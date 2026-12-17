"""Training CLI commands for lifecycle, readiness, and dataset inspection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from ..feature_gates import gated_cli

if TYPE_CHECKING:
    from ..manager import AFSManager

# =============================================================================
# Training Commands
# =============================================================================


def training_memory_export_command(args: argparse.Namespace) -> int:
    """Export memory entries to TrainingSample JSONL."""
    from ..config import load_config_model
    from ..training_export_scope import resolve_memory_export_tree

    raw_requester_path = getattr(args, "path", None)
    requester_path = (
        Path(raw_requester_path).expanduser().resolve()
        if raw_requester_path
        else Path.cwd().resolve()
    )
    config = load_config_model(
        config_path=Path(args.config) if args.config else None,
        start_dir=requester_path,
    )
    memory_cfg = config.memory_export
    context_root = (
        Path(args.context_root).expanduser().resolve()
        if args.context_root
        else config.general.context_root
    )
    memory_root_override = (
        Path(args.memory_root).expanduser().resolve() if args.memory_root else None
    )
    output_path = Path(args.output).expanduser().resolve()

    require_quality = memory_cfg.require_quality
    if args.require_quality is True:
        require_quality = True
    elif args.no_require_quality is True:
        require_quality = False

    try:
        with resolve_memory_export_tree(
            Path(context_root),
            config=config,
            requester_path=requester_path,
            memory_root_override=memory_root_override,
            sensitivity_patterns=config.sensitivity.never_export,
        ) as export_tree:
            try:
                from ..training import export_memory_to_dataset
            except ImportError:
                print(
                    "afs training memory-export requires a companion training extension "
                    "exporting afs.training.export_memory_to_dataset.",
                    file=sys.stderr,
                )
                return 1

            result = export_memory_to_dataset(
                export_tree.export_root,
                output_path,
                default_domain=args.domain,
                allow_raw=args.allow_raw or memory_cfg.allow_raw,
                allow_raw_tags=args.allow_raw_tag or memory_cfg.allow_raw_tags,
                default_instruction=args.default_instruction
                or memory_cfg.default_instruction,
                include_tags=args.include_tag,
                exclude_tags=args.exclude_tag,
                limit=args.limit
                if args.limit is not None
                else (memory_cfg.limit or None),
                require_quality=require_quality,
                min_quality_score=(
                    args.min_quality_score
                    if args.min_quality_score is not None
                    else memory_cfg.min_quality_score
                ),
                score_profile=args.score_profile or memory_cfg.score_profile,
                enable_asar=args.enable_asar or memory_cfg.enable_asar,
                redact=not args.no_redact,
            )
    except PermissionError as exc:
        print(f"memory export refused: {exc}", file=sys.stderr)
        return 2

    print(result.summary())
    print(f"scope: {export_tree.scope_id}")
    print(f"output: {output_path}")
    return 0


def training_antigravity_status_command(args: argparse.Namespace) -> int:
    """Show Antigravity capture status."""
    from ..antigravity_status import antigravity_status

    db_path = Path(args.db_path).expanduser().resolve() if args.db_path else None
    state_keys = list(args.state_key or [])
    status = antigravity_status(db_path=db_path, state_keys=state_keys or None)

    if args.json:
        print(json.dumps(status, indent=2))
        return 0

    print(f"db_path: {status['db_path']}")
    print(f"db_exists: {status['db_exists']}")
    print(f"payload_count: {status['payload_count']}")
    print(f"last_sync: {status['last_sync'] or '(none)'}")
    if status["error"]:
        print(f"error: {status['error']}")
    return 0


# =============================================================================
# Phase 2 Training Integration Commands
# =============================================================================


def _training_start_dir(args: argparse.Namespace) -> Path:
    raw_path = getattr(args, "path", None)
    if raw_path:
        return Path(raw_path).expanduser().resolve()
    return Path.cwd()


def _resolve_training_runtime(
    args: argparse.Namespace,
) -> tuple[AFSManager, Path]:
    from ..manager import AFSManager
    from ._utils import load_runtime_config_from_args, resolve_context_paths

    config, _config_path = load_runtime_config_from_args(
        args,
        start_dir=_training_start_dir(args),
    )
    manager = AFSManager(config=config)
    _project_path, context_path, _context_root, _context_dir = resolve_context_paths(
        args,
        manager,
    )
    return manager, context_path


def _resolve_run_dir(manager: AFSManager, context_path: Path, run_id: str) -> Path:
    from ..training import run_root

    candidate = Path(run_id).expanduser()
    if candidate.exists():
        return candidate.resolve()
    return run_root(manager, context_path, run_id)


def _print_run_summary(status: dict[str, object]) -> None:
    print(f"Run: {status.get('run_id')}")
    print(f"Status: {status.get('status')}")
    print(f"Name: {status.get('name')}")
    print(f"Workdir: {status.get('workdir')}")
    print(f"Log: {status.get('log_path')}")
    process = status.get("process")
    if isinstance(process, dict):
        print(f"PID: {process.get('pid')}")
        print(f"Elapsed: {process.get('elapsed')}")
        print(f"CPU: {process.get('cpu_percent')}")


def training_dataset_stats_command(args: argparse.Namespace) -> int:
    """Write dataset stats artifacts to scratchpad and stdout."""
    from ..training import (
        build_dataset_stats,
        dataset_artifact_root,
        dataset_id_for_path,
        write_dataset_artifacts,
    )

    dataset_path = Path(args.dataset).expanduser().resolve()
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    manager, context_path = _resolve_training_runtime(args)
    dataset_id = dataset_id_for_path(dataset_path, explicit_name=args.name)
    stats = build_dataset_stats(dataset_path)
    stats["dataset_id"] = dataset_id
    artifact_root = dataset_artifact_root(manager, context_path, dataset_id)
    manifest = {
        "dataset_id": dataset_id,
        "dataset_path": str(dataset_path),
        "artifact_root": str(artifact_root),
        "updated_at": stats["generated_at"],
        "available_artifacts": {
            "stats_json": str(artifact_root / "stats.json"),
            "stats_md": str(artifact_root / "stats.md"),
        },
    }
    write_dataset_artifacts(artifact_root, manifest=manifest, stats=stats)

    if args.json:
        print(json.dumps({**stats, "artifact_root": str(artifact_root)}, indent=2))
        return 0

    print(f"Dataset: {dataset_path}")
    print(f"Artifact root: {artifact_root}")
    print(f"Total rows: {stats['total_rows']}")
    print(f"Max chars: {stats['max_chars']}")
    for split in stats["splits"]:
        print(
            f"  {split['split']}: {split['rows']} rows, avg_chars={split['avg_chars']}, max_chars={split['max_chars']}"
        )
    return 0


def training_dataset_outliers_command(args: argparse.Namespace) -> int:
    """Write dataset outlier artifacts to scratchpad and stdout."""
    from ..training import (
        build_dataset_outliers,
        dataset_artifact_root,
        dataset_id_for_path,
        write_dataset_artifacts,
    )

    dataset_path = Path(args.dataset).expanduser().resolve()
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        return 1

    manager, context_path = _resolve_training_runtime(args)
    dataset_id = dataset_id_for_path(dataset_path, explicit_name=args.name)
    report = build_dataset_outliers(dataset_path, limit=args.limit)
    report["dataset_id"] = dataset_id
    artifact_root = dataset_artifact_root(manager, context_path, dataset_id)
    manifest = {
        "dataset_id": dataset_id,
        "dataset_path": str(dataset_path),
        "artifact_root": str(artifact_root),
        "updated_at": report["generated_at"],
        "available_artifacts": {
            "outliers_json": str(artifact_root / "outliers.json"),
            "outliers_md": str(artifact_root / "outliers.md"),
        },
    }
    write_dataset_artifacts(artifact_root, manifest=manifest, outliers=report)

    if args.json:
        print(json.dumps({**report, "artifact_root": str(artifact_root)}, indent=2))
        return 0

    print(f"Dataset: {dataset_path}")
    print(f"Artifact root: {artifact_root}")
    for row in report["rows"]:
        print(
            f"  {row['split']}:{row['line']} total_chars={row['total_chars']} tool_calls={row['tool_call_count']} preview={row['preview']}"
        )
    return 0


def training_run_start_command(args: argparse.Namespace) -> int:
    """Start a detached training run from a JSON/TOML spec."""
    from ..training import start_run

    spec_path = Path(args.spec).expanduser().resolve()
    if not spec_path.exists():
        print(f"Run spec not found: {spec_path}", file=sys.stderr)
        return 1

    manager, context_path = _resolve_training_runtime(args)
    status = start_run(manager, context_path, spec_path)
    if args.json:
        print(json.dumps(status, indent=2))
        return 0
    _print_run_summary(status)
    return 0


def training_run_status_command(args: argparse.Namespace) -> int:
    """Refresh and print run status."""
    from ..training import refresh_run_status

    manager, context_path = _resolve_training_runtime(args)
    run_dir = _resolve_run_dir(manager, context_path, args.run_id)
    status_path = run_dir / "status.json"
    if not status_path.exists():
        print(f"Run status not found: {status_path}", file=sys.stderr)
        return 1

    status = refresh_run_status(run_dir)
    if args.json:
        print(json.dumps(status, indent=2))
        return 0
    _print_run_summary(status)
    return 0


def training_run_stop_command(args: argparse.Namespace) -> int:
    """Stop a detached training run."""
    from ..training import stop_run

    manager, context_path = _resolve_training_runtime(args)
    run_dir = _resolve_run_dir(manager, context_path, args.run_id)
    status_path = run_dir / "status.json"
    if not status_path.exists():
        print(f"Run status not found: {status_path}", file=sys.stderr)
        return 1

    status = stop_run(run_dir, force=args.force)
    if args.json:
        print(json.dumps(status, indent=2))
        return 0
    _print_run_summary(status)
    return 0


def training_freshness_gate_command(args: argparse.Namespace) -> int:
    """Check context freshness before training."""
    from ..models import MountType
    from ..training_integration.freshness_gate import (
        FreshnessGateConfig,
        check_training_readiness,
    )

    manager, context_path = _resolve_training_runtime(args)

    gate_config = FreshnessGateConfig(
        min_score=args.min_score,
        decay_hours=args.decay_hours,
        block_on_failure=not args.warn_only,
    )
    if args.mount:
        try:
            gate_config.mount_types = [MountType(m) for m in args.mount]
        except ValueError as exc:
            print(f"Invalid mount type: {exc}", file=sys.stderr)
            return 1

    report = check_training_readiness(
        context_path, config=gate_config, afs_config=manager.config
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "READY" if report.ready else "BLOCKED"
        print(f"Training readiness: {status} (overall: {report.overall_score:.3f})")
        for mount in report.mounts:
            icon = "+" if mount.status == "ready" else "-"
            print(f"  {icon} {mount.mount_type}: {mount.score:.3f} ({mount.status})")
            if mount.stale_files:
                print(f"    {mount.stale_files}/{mount.file_count} files stale")
        for warning in report.warnings:
            print(f"  ! {warning}")
    return 0 if report.ready else 1


def training_extract_sessions_command(args: argparse.Namespace) -> int:
    """Extract training data from session replay timelines."""
    from ..training_integration.session_source import (
        SessionExtractionConfig,
        extract_from_sessions,
    )

    manager, context_path = _resolve_training_runtime(args)
    output_path = Path(args.output).expanduser().resolve()

    extraction_config = SessionExtractionConfig(
        quality_floor=args.quality_floor,
    )

    result = extract_from_sessions(
        context_path,
        output_path=output_path,
        config=extraction_config,
        session_limit=args.session_limit,
        afs_config=manager.config,
    )

    if args.json:
        print(json.dumps({
            "sessions_scanned": result.sessions_scanned,
            "sessions_with_data": result.sessions_with_data,
            "samples_extracted": result.samples_extracted,
            "samples_filtered": result.samples_filtered,
            "output_path": str(result.output_path),
        }, indent=2))
    else:
        print(f"Sessions scanned: {result.sessions_scanned}")
        print(f"Sessions with data: {result.sessions_with_data}")
        print(f"Samples extracted: {result.samples_extracted}")
        print(f"Samples filtered: {result.samples_filtered}")
        print(f"Output: {result.output_path}")
    return 0


def training_generate_router_command(args: argparse.Namespace) -> int:
    """Generate router training data from agent capabilities."""
    from ..generators.router_from_capabilities import (
        RouterDatasetConfig,
        generate_router_dataset,
    )
    from ._utils import load_runtime_config_from_args

    config, _config_path = load_runtime_config_from_args(
        args,
        start_dir=_training_start_dir(args),
    )
    output_path = Path(args.output).expanduser().resolve()
    router_config = RouterDatasetConfig(
        samples_per_agent=args.samples_per_agent,
        include_agents_without_capabilities=args.include_all,
    )

    result = generate_router_dataset(
        output_path=output_path,
        config=router_config,
        afs_config=config,
    )

    if args.json:
        print(json.dumps({
            "agents_processed": result.agents_processed,
            "agents_with_capabilities": result.agents_with_capabilities,
            "samples_generated": result.samples_generated,
            "agent_sample_counts": result.agent_sample_counts,
            "output_path": str(result.output_path),
        }, indent=2))
    else:
        print(f"Agents processed: {result.agents_processed}")
        print(f"With capabilities: {result.agents_with_capabilities}")
        print(f"Samples generated: {result.samples_generated}")
        for agent, count in sorted(result.agent_sample_counts.items()):
            print(f"  {agent}: {count} samples")
        print(f"Output: {result.output_path}")
    return 0


# =============================================================================
# Parser Registration
# =============================================================================


def register_parsers(subparsers: argparse._SubParsersAction) -> None:
    """Register training command parsers."""

    # =========================================================================
    # Training
    # =========================================================================
    training_parser = subparsers.add_parser(
        "training",
        help="Training utilities (optional; requires AFS_ENABLE_TRAINING or afs[training]).",
    )
    training_sub = training_parser.add_subparsers(dest="training_command")

    # training memory-export
    train_memory = training_sub.add_parser(
        "memory-export", help="Export memory entries to TrainingSample JSONL."
    )
    train_memory.add_argument("--config", help="Config path.")
    train_memory.add_argument("--context-root", help="Context root override.")
    train_memory.add_argument(
        "--path",
        help="Registered project path for v2 scope authorization (default: cwd).",
    )
    train_memory.add_argument(
        "--memory-root",
        help="Administrative memory directory override (bypasses v2 project scope).",
    )
    train_memory.add_argument("--output", required=True, help="Output JSONL path.")
    train_memory.add_argument("--domain", default="memory", help="Default domain.")
    train_memory.add_argument(
        "--allow-raw",
        action="store_true",
        help="Allow raw content entries without explicit instruction/output.",
    )
    train_memory.add_argument(
        "--allow-raw-tag",
        action="append",
        help="Tag required to include raw content entries (repeatable).",
    )
    train_memory.add_argument(
        "--include-tag",
        action="append",
        help="Only export entries matching this tag (repeatable).",
    )
    train_memory.add_argument(
        "--exclude-tag",
        action="append",
        help="Skip entries matching this tag (repeatable).",
    )
    train_memory.add_argument(
        "--default-instruction",
        help="Instruction to use when allow-raw is set.",
    )
    quality_group = train_memory.add_mutually_exclusive_group()
    quality_group.add_argument(
        "--require-quality",
        dest="require_quality",
        action="store_true",
        default=None,
        help="Require quality scoring (overrides config).",
    )
    quality_group.add_argument(
        "--no-require-quality",
        dest="no_require_quality",
        action="store_true",
        default=None,
        help="Disable quality scoring (overrides config).",
    )
    train_memory.add_argument(
        "--min-quality-score",
        type=float,
        help="Minimum quality score to export.",
    )
    train_memory.add_argument(
        "--score-profile",
        help="Scoring profile (generic, dialogue, or asm).",
    )
    train_memory.add_argument(
        "--enable-asar",
        action="store_true",
        help="Enable asar validation in scoring.",
    )
    train_memory.add_argument(
        "--no-redact",
        action="store_true",
        help="Disable secret redaction.",
    )
    train_memory.add_argument(
        "--limit",
        type=int,
        help="Maximum number of exported samples.",
    )
    train_memory.set_defaults(func=gated_cli("training")(training_memory_export_command))


    train_antigravity_status = training_sub.add_parser(
        "antigravity-status",
        help="Show Antigravity capture status.",
    )
    train_antigravity_status.add_argument("--config", help="Config path.")
    train_antigravity_status.add_argument(
        "--db-path", help="Antigravity state.vscdb path."
    )
    train_antigravity_status.add_argument(
        "--state-key",
        action="append",
        help="State key to read from the DB (repeatable).",
    )
    train_antigravity_status.add_argument(
        "--json", action="store_true", help="Output JSON."
    )
    train_antigravity_status.set_defaults(func=gated_cli("training")(training_antigravity_status_command))


    # =========================================================================
    # Phase 2 Training Integrations
    # =========================================================================

    def add_context_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", help="Config path.")
        parser.add_argument("--path", help="Project path.")
        parser.add_argument("--context-root", help="Context root override.")
        parser.add_argument("--context-dir", help="Context directory name.")

    training_freshness = training_sub.add_parser(
        "freshness-gate",
        help="Check context freshness before training.",
    )
    add_context_args(training_freshness)
    training_freshness.add_argument(
        "--min-score",
        type=float,
        default=0.3,
        help="Minimum freshness score to pass (default: 0.3).",
    )
    training_freshness.add_argument(
        "--decay-hours",
        type=float,
        default=168.0,
        help="Decay window in hours (default: 168).",
    )
    training_freshness.add_argument(
        "--mount",
        action="append",
        help="Mount types to check (default: knowledge, tools, history, scratchpad).",
    )
    training_freshness.add_argument(
        "--warn-only",
        action="store_true",
        help="Warn on stale mounts but don't fail.",
    )
    training_freshness.add_argument("--json", action="store_true", help="Output JSON.")
    training_freshness.set_defaults(func=gated_cli("training")(training_freshness_gate_command))

    training_extract = training_sub.add_parser(
        "extract-sessions",
        help="Extract training data from session replay timelines.",
    )
    add_context_args(training_extract)
    training_extract.add_argument(
        "--output",
        default="session_replay_training.jsonl",
        help="Output JSONL path (default: session_replay_training.jsonl).",
    )
    training_extract.add_argument(
        "--session-limit",
        type=int,
        default=20,
        help="Max sessions to scan (default: 20).",
    )
    training_extract.add_argument(
        "--quality-floor",
        type=float,
        default=0.6,
        help="Minimum quality score (default: 0.6).",
    )
    training_extract.add_argument("--json", action="store_true", help="Output JSON.")
    training_extract.set_defaults(func=gated_cli("training")(training_extract_sessions_command))

    training_router = training_sub.add_parser(
        "generate-router-data",
        help="Generate router training data from agent capabilities.",
    )
    training_router.add_argument("--config", help="Config path.")
    training_router.add_argument("--path", help="Project path used for runtime config discovery.")
    training_router.add_argument(
        "--output",
        default="router_from_capabilities.jsonl",
        help="Output JSONL path (default: router_from_capabilities.jsonl).",
    )
    training_router.add_argument(
        "--samples-per-agent",
        type=int,
        default=10,
        help="Max samples per agent (default: 10).",
    )
    training_router.add_argument(
        "--include-all",
        action="store_true",
        help="Include agents without declared capabilities.",
    )
    training_router.add_argument("--json", action="store_true", help="Output JSON.")
    training_router.set_defaults(func=gated_cli("training")(training_generate_router_command))

    training_dataset = training_sub.add_parser(
        "dataset",
        help="Dataset lifecycle commands.",
    )
    training_dataset_sub = training_dataset.add_subparsers(dest="training_dataset_command")

    training_dataset_stats = training_dataset_sub.add_parser(
        "stats",
        help="Summarize a dataset and write scratchpad artifacts.",
    )
    add_context_args(training_dataset_stats)
    training_dataset_stats.add_argument("dataset", help="Dataset directory or JSONL file.")
    training_dataset_stats.add_argument("--name", help="Dataset id override for artifact paths.")
    training_dataset_stats.add_argument("--json", action="store_true", help="Output JSON.")
    training_dataset_stats.set_defaults(func=gated_cli("training")(training_dataset_stats_command))

    training_dataset_outliers = training_dataset_sub.add_parser(
        "outliers",
        help="Show largest dataset rows and write scratchpad artifacts.",
    )
    add_context_args(training_dataset_outliers)
    training_dataset_outliers.add_argument("dataset", help="Dataset directory or JSONL file.")
    training_dataset_outliers.add_argument("--name", help="Dataset id override for artifact paths.")
    training_dataset_outliers.add_argument("--limit", type=int, default=10, help="Rows to report.")
    training_dataset_outliers.add_argument("--json", action="store_true", help="Output JSON.")
    training_dataset_outliers.set_defaults(func=gated_cli("training")(training_dataset_outliers_command))

    training_run = training_sub.add_parser(
        "run",
        help="Detached run lifecycle commands.",
    )
    training_run_sub = training_run.add_subparsers(dest="training_run_command")

    training_run_start = training_run_sub.add_parser(
        "start",
        help="Start a detached run from a JSON or TOML spec.",
    )
    add_context_args(training_run_start)
    training_run_start.add_argument("spec", help="Path to a JSON or TOML run spec.")
    training_run_start.add_argument("--json", action="store_true", help="Output JSON.")
    training_run_start.set_defaults(func=gated_cli("training")(training_run_start_command))

    training_run_status = training_run_sub.add_parser(
        "status",
        help="Refresh and print run status.",
    )
    add_context_args(training_run_status)
    training_run_status.add_argument("run_id", help="Run id or run artifact directory.")
    training_run_status.add_argument("--json", action="store_true", help="Output JSON.")
    training_run_status.set_defaults(func=gated_cli("training")(training_run_status_command))

    training_run_stop = training_run_sub.add_parser(
        "stop",
        help="Stop a detached run.",
    )
    add_context_args(training_run_stop)
    training_run_stop.add_argument("run_id", help="Run id or run artifact directory.")
    training_run_stop.add_argument("--force", action="store_true", help="Send SIGKILL if SIGTERM does not stop the run.")
    training_run_stop.add_argument("--json", action="store_true", help="Output JSON.")
    training_run_stop.set_defaults(func=gated_cli("training")(training_run_stop_command))
