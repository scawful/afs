"""Filesystem CLI commands for agentic context operations."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..context_fs import ContextEntry, ContextFileSystem, FileMountType
from ..context_index import ContextSQLiteIndex
from ..context_layout import LAYOUT_VERSION, detect_layout_version
from ..models import ContextCategory, MountType
from ..project_registry import COMMON_SCOPE_ID, ProjectRegistry
from ..scopes import ResolvedScope, resolve_scope
from ._utils import load_manager, parse_mount_type, resolve_context_paths


@dataclass(frozen=True)
class _FileAccess:
    """Resolved CLI filesystem boundary and presentation metadata."""

    fs: ContextFileSystem
    context_path: Path
    scope_id: str
    layout_version: int
    resolved_scope: ResolvedScope

    @property
    def scoped(self) -> bool:
        return self.layout_version == LAYOUT_VERSION

    def entry_payload(self, entry: ContextEntry) -> dict[str, object]:
        payload = entry.to_dict()
        if self.scoped:
            payload["path"] = entry.relative_path
        payload["scope_id"] = self.scope_id
        return payload

    def display_path(self, target: Path, mount_type: FileMountType) -> str:
        if not self.scoped:
            return str(target)
        return target.relative_to(self.fs.resolve_mount_root(mount_type)).as_posix()


def _resolve_file_access(
    args: argparse.Namespace,
    manager: Any,
    mount_types: tuple[FileMountType, ...],
) -> _FileAccess:
    """Resolve the current/common v2 scope without exposing internal mounts."""

    try:
        project_path, context_path, _context_root, _context_dir = resolve_context_paths(
            args, manager
        )
    except FileNotFoundError:
        configured_root = manager.config.general.context_root.expanduser().resolve()
        if not bool(getattr(args, "common", False)) or (
            detect_layout_version(configured_root) != LAYOUT_VERSION
        ):
            raise
        project_path = (
            Path(args.path).expanduser().resolve() if args.path else Path.cwd().resolve()
        )
        context_path = configured_root

    version = detect_layout_version(context_path)
    if version != LAYOUT_VERSION:
        if any(not isinstance(mount_type, MountType) for mount_type in mount_types):
            raise PermissionError("'human' is available only in a v2 context")
        resolved = resolve_scope(context_path, requester_path=project_path)
        return _FileAccess(
            ContextFileSystem(manager, context_path),
            context_path,
            COMMON_SCOPE_ID,
            version,
            resolved,
        )

    categories: dict[FileMountType, ContextCategory] = {}
    for mount_type in mount_types:
        category = (
            mount_type
            if isinstance(mount_type, ContextCategory)
            else ContextCategory.from_mount_type(mount_type)
        )
        if category is None:
            raise PermissionError(
                f"{mount_type.value!r} is an internal v2 mount and is not available "
                "through `afs files`; choose one of history, memory, scratchpad, "
                "knowledge, tools, or human"
            )
        categories[mount_type] = category

    resolved = resolve_scope(
        context_path,
        requester_path=project_path,
        common=bool(getattr(args, "common", False)),
    )
    registry = ProjectRegistry(context_path)
    requester_path = resolved.requester_path
    if requester_path is None:
        raise PermissionError("v2 file access requires a requester path")
    scoped_roots = {}
    for mount_type, category in categories.items():
        _scope_id, root = registry.resolve_scope_root(
            category,
            requester_path=requester_path,
            scope_id=resolved.scope_id,
        )
        scoped_roots[mount_type] = root
    return _FileAccess(
        ContextFileSystem(
            manager,
            context_path,
            scoped_mount_roots=scoped_roots,
        ),
        context_path,
        resolved.scope_id,
        version,
        resolved,
    )


def _parse_file_mount(value: str) -> FileMountType:
    """Parse a legacy mount or the v2-only human category."""

    if value == ContextCategory.HUMAN.value:
        return ContextCategory.HUMAN
    return parse_mount_type(value)


def fs_read_command(args: argparse.Namespace) -> int:
    """Read a file from a context mount."""
    config_path = Path(args.config) if args.config else None
    manager = load_manager(config_path)
    mount_type = _parse_file_mount(args.mount_type)
    try:
        access = _resolve_file_access(args, manager, (mount_type,))
        fs = access.fs
        content, digest = fs.read_text_with_hash(
            mount_type,
            args.relative_path,
            encoding=args.encoding,
            errors=args.errors,
        )
        entry = fs.stat_entry(mount_type, args.relative_path)
    except (OSError, ValueError, PermissionError) as exc:
        print(str(exc))
        return 1

    if args.json:
        payload = access.entry_payload(entry)
        payload.update(
            {
                "mount_type": mount_type.value,
                "context_path": str(access.context_path),
                "layout_version": access.layout_version,
                "content": content,
                "sha256": digest,
            }
        )
        print(json.dumps(payload, indent=2))
        return 0

    sys.stdout.write(content)
    return 0


def fs_write_command(args: argparse.Namespace) -> int:
    """Write a file into a context mount."""
    config_path = Path(args.config) if args.config else None
    manager = load_manager(config_path)
    mount_type = _parse_file_mount(args.mount_type)

    if args.content is not None and args.input:
        print("Provide only one of --content or --input.")
        return 1

    if args.input:
        try:
            content = Path(args.input).read_text(
                encoding=args.encoding, errors=args.errors
            )
        except OSError as exc:
            print(str(exc))
            return 1
    elif args.content is not None:
        content = args.content
    else:
        try:
            content = (
                sys.stdin.buffer.read().decode(args.encoding, errors=args.errors)
                if hasattr(sys.stdin, "buffer") else sys.stdin.read()
            )
        except (OSError, UnicodeError) as exc:
            print(str(exc))
            return 1

    try:
        access = _resolve_file_access(args, manager, (mount_type,))
        fs = access.fs
        target = fs.write_text(
            mount_type,
            args.relative_path,
            content,
            encoding=args.encoding,
            append=args.append,
            mkdirs=args.mkdirs,
            if_match=args.if_match,
        )
    except (OSError, ValueError, PermissionError) as exc:
        print(str(exc))
        return 1

    relative_path = access.display_path(target, mount_type)
    if args.json:
        print(
            json.dumps(
                {
                    "mount_type": mount_type.value,
                    "context_path": str(access.context_path),
                    "layout_version": access.layout_version,
                    "scope_id": access.scope_id,
                    "path": relative_path,
                    "relative_path": relative_path,
                    "written": True,
                    "append": bool(args.append),
                },
                indent=2,
            )
        )
        return 0

    print(f"wrote: {relative_path}")
    return 0


def fs_push_command(args: argparse.Namespace) -> int:
    """Push one UTF-8 context file using a destination-side conditional write."""
    import subprocess

    from ..file_transfer import push_text

    manager = load_manager(Path(args.config) if args.config else None)
    mount = _parse_file_mount(args.mount_type)
    try:
        access = _resolve_file_access(args, manager, (mount,))
        content, digest = access.fs.read_text_with_hash(
            mount, args.relative_path, errors="strict", preserve_newlines=True
        )
        remote_common = bool(
            getattr(args, "remote_common", False)
            or (getattr(args, "common", False) and not args.remote_project)
        )
        result = push_text(
            content, host=args.host, mount=args.destination_mount or mount.value,
            destination=args.destination or args.relative_path, if_match=args.if_match,
            context_root=args.remote_context_root, project_path=args.remote_project,
            remote_afs=args.remote_afs, mkdirs=args.mkdirs, common=remote_common,
        )
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(str(exc))
        return 1
    result["source_sha256"] = digest
    print(json.dumps(result, indent=2) if args.json else f"wrote: {args.host}:{result['destination']}")
    return 0


def fs_list_command(args: argparse.Namespace) -> int:
    """List files in a context mount."""
    config_path = Path(args.config) if args.config else None
    manager = load_manager(config_path)
    mount_type = _parse_file_mount(args.mount_type)

    include_files = not args.dirs_only
    include_dirs = not args.files_only
    try:
        access = _resolve_file_access(args, manager, (mount_type,))
        fs = access.fs
        if access.scoped and not fs.resolve_mount_root(mount_type).exists():
            # Validate the requested subpath even though there is nothing to list.
            fs.resolve_path(mount_type, args.relative)
            entries = []
        else:
            entries = fs.list_entries(
                mount_type,
                relative_path=args.relative,
                max_depth=args.max_depth,
                glob_patterns=args.glob,
                include_files=include_files,
                include_dirs=include_dirs,
            )
    except (OSError, ValueError, PermissionError) as exc:
        print(str(exc))
        return 1

    if args.json:
        payload = {
            "mount_type": mount_type.value,
            "context_path": str(fs.context_path),
            "layout_version": access.layout_version,
            "scope_id": access.scope_id,
            "entries": [access.entry_payload(entry) for entry in entries],
        }
        print(json.dumps(payload, indent=2))
        return 0

    for entry in entries:
        kind = "dir" if entry.is_dir else "file"
        print(f"{kind}\t{entry.relative_path}")
    return 0


def fs_info_command(args: argparse.Namespace) -> int:
    """Show metadata for a context path."""
    config_path = Path(args.config) if args.config else None
    manager = load_manager(config_path)
    mount_type = _parse_file_mount(args.mount_type)

    try:
        access = _resolve_file_access(args, manager, (mount_type,))
        fs = access.fs
        entry = fs.stat_entry(mount_type, args.relative_path)
    except (OSError, ValueError, PermissionError) as exc:
        print(str(exc))
        return 1

    if args.json:
        payload = access.entry_payload(entry)
        payload.update(
            {
                "mount_type": mount_type.value,
                "context_path": str(access.context_path),
                "layout_version": access.layout_version,
            }
        )
        print(json.dumps(payload, indent=2))
        return 0

    print(f"path: {entry.relative_path}")
    print(f"type: {'dir' if entry.is_dir else 'file'}")
    print(f"size: {entry.size_bytes}")
    print(f"modified: {entry.modified_at}")
    return 0


def fs_delete_command(args: argparse.Namespace) -> int:
    """Delete a file or directory from a context mount."""
    config_path = Path(args.config) if args.config else None
    manager = load_manager(config_path)
    mount_type = _parse_file_mount(args.mount_type)

    try:
        access = _resolve_file_access(args, manager, (mount_type,))
        fs = access.fs
        target, root = fs.resolve_path(mount_type, args.relative_path)
    except (OSError, ValueError, PermissionError) as exc:
        print(str(exc))
        return 1

    if target == root:
        print("Refusing to delete an entire mount root.")
        return 1
    if not target.exists() and not target.is_symlink():
        print(f"Path not found: {target}")
        return 1

    is_symlink = target.is_symlink()
    is_dir = target.is_dir() and not is_symlink
    relative_path = target.relative_to(root).as_posix()
    canonical_relative_path = fs.canonical_relative_path(
        mount_type, args.relative_path
    )

    try:
        if is_symlink or target.is_file():
            target.unlink()
        elif is_dir:
            if args.recursive:
                shutil.rmtree(target)
            else:
                target.rmdir()
        else:
            raise OSError(f"Unsupported path type: {target}")
    except (OSError, ValueError, PermissionError) as exc:
        print(str(exc))
        return 1

    index = ContextSQLiteIndex(manager, access.context_path)
    index_mount_type = _as_index_mount_type(mount_type)
    if index_mount_type is None:
        rows_deleted = 0
    elif is_dir:
        rows_deleted = index.delete_relative_prefix(
            index_mount_type, canonical_relative_path
        )
    else:
        rows_deleted = index.delete_relative_path(
            index_mount_type, canonical_relative_path
        )

    if args.json:
        print(
            json.dumps(
                {
                    "mount_type": mount_type.value,
                    "context_path": str(fs.context_path),
                    "layout_version": access.layout_version,
                    "scope_id": access.scope_id,
                    "path": relative_path if access.scoped else str(target),
                    "relative_path": relative_path,
                    "deleted": True,
                    "recursive": bool(args.recursive),
                    "rows_deleted": rows_deleted,
                },
                indent=2,
            )
        )
        return 0

    print(f"deleted: {relative_path if access.scoped else target}")
    return 0


def fs_move_command(args: argparse.Namespace) -> int:
    """Move or rename a path within the context filesystem."""
    config_path = Path(args.config) if args.config else None
    manager = load_manager(config_path)
    source_mount_type = _parse_file_mount(args.source_mount_type)
    destination_mount_type = _parse_file_mount(args.destination_mount_type)

    try:
        access = _resolve_file_access(
            args,
            manager,
            (source_mount_type, destination_mount_type),
        )
        fs = access.fs
        source, source_root = fs.resolve_path(
            source_mount_type, args.source_relative_path
        )
        destination, destination_root = fs.resolve_path(
            destination_mount_type, args.destination_relative_path
        )
    except (OSError, ValueError, PermissionError) as exc:
        print(str(exc))
        return 1

    if not source.exists() and not source.is_symlink():
        print(f"Path not found: {source}")
        return 1
    if access.scoped and source == source_root:
        print("Refusing to move an entire scope root.")
        return 1
    if destination.exists() or destination.is_symlink():
        print(f"Destination already exists: {destination}")
        return 1
    if source.is_dir() and not source.is_symlink():
        try:
            destination.relative_to(source)
        except ValueError:
            pass
        else:
            print("Destination cannot be inside source directory.")
            return 1
    if access.scoped and not destination_root.exists():
        destination_root.mkdir(parents=True, exist_ok=True)
    if not destination.parent.exists():
        if not args.mkdirs:
            print(f"Parent directory missing: {destination.parent}")
            return 1
        destination.parent.mkdir(parents=True, exist_ok=True)
    if destination == destination_root:
        print("Destination must include a relative path inside the destination mount.")
        return 1

    try:
        shutil.move(str(source), str(destination))
    except (OSError, ValueError, PermissionError) as exc:
        print(str(exc))
        return 1

    index = ContextSQLiteIndex(manager, access.context_path)
    mounts_to_rebuild = list(
        {
            mount_type
            for candidate in (source_mount_type, destination_mount_type)
            if (mount_type := _as_index_mount_type(candidate)) is not None
        }
    )
    index_settings = manager.config.context_index
    summary = (
        index.rebuild_scoped(
            access.resolved_scope,
            mount_types=mounts_to_rebuild,
            include_content=index_settings.include_content,
            max_file_size_bytes=index_settings.max_file_size_bytes,
            max_content_chars=index_settings.max_content_chars,
        )
        if access.scoped
        else index.rebuild(
            mount_types=mounts_to_rebuild,
            include_content=index_settings.include_content,
            max_file_size_bytes=index_settings.max_file_size_bytes,
            max_content_chars=index_settings.max_content_chars,
        )
    )

    if args.json:
        print(
            json.dumps(
                {
                    "context_path": str(fs.context_path),
                    "layout_version": access.layout_version,
                    "scope_id": access.scope_id,
                    "source_mount_type": source_mount_type.value,
                    "destination_mount_type": destination_mount_type.value,
                    "source": access.display_path(source, source_mount_type),
                    "destination": access.display_path(
                        destination, destination_mount_type
                    ),
                    "index_rebuild": summary.to_dict(),
                },
                indent=2,
            )
        )
        return 0

    print(
        "moved: "
        f"{access.display_path(source, source_mount_type)} -> "
        f"{access.display_path(destination, destination_mount_type)}"
    )
    return 0


def register_parsers(subparsers: argparse._SubParsersAction) -> None:
    """Register filesystem command parsers."""
    from ..models import MountType

    fs_parser = subparsers.add_parser(
        "fs",
        aliases=["files"],
        help="Read and manage context files (friendly alias: files).",
    )
    fs_sub = fs_parser.add_subparsers(dest="fs_command")
    mount_choices = sorted(
        {mount.value for mount in MountType} | {"messages"}
        | {category.value for category in ContextCategory}
    )

    def add_context_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--config", help="Config path.")
        parser.add_argument("--path", help="Project path.")
        parser.add_argument("--context-root", help="Context root override.")
        parser.add_argument("--context-dir", help="Context directory name.")
        parser.add_argument(
            "--common",
            action="store_true",
            help="Use the shared common scope in a v2 context.",
        )

    def add_encoding_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--encoding", default="utf-8", help="Text encoding.")
        parser.add_argument("--errors", default="replace", help="Decode error handling.")

    fs_read = fs_sub.add_parser("read", help="Read a file from context.")
    add_context_args(fs_read)
    fs_read.add_argument("mount_type", choices=mount_choices, help="Mount type.")
    fs_read.add_argument("relative_path", help="Path relative to mount root.")
    add_encoding_args(fs_read)
    fs_read.add_argument("--json", action="store_true", help="Output JSON.")
    fs_read.set_defaults(func=fs_read_command)

    fs_write = fs_sub.add_parser("write", help="Write a file into context.")
    add_context_args(fs_write)
    fs_write.add_argument("mount_type", choices=mount_choices, help="Mount type.")
    fs_write.add_argument("relative_path", help="Path relative to mount root.")
    add_encoding_args(fs_write)
    fs_write.add_argument("--content", help="Inline content to write.")
    fs_write.add_argument("--input", help="Read content from file.")
    fs_write.add_argument("--if-match", help="Require destination SHA-256, or missing to create.")
    fs_write.add_argument("--append", action="store_true", help="Append to file.")
    fs_write.add_argument("--mkdirs", action="store_true", help="Create parent dirs.")
    fs_write.add_argument("--json", action="store_true", help="Output JSON.")
    fs_write.set_defaults(func=fs_write_command)

    fs_push = fs_sub.add_parser("push", help="Push one UTF-8 file over SSH, guarded by destination hash.")
    add_context_args(fs_push)
    fs_push.add_argument("mount_type", choices=mount_choices)
    fs_push.add_argument("relative_path")
    fs_push.add_argument("--host", required=True, help="SSH host alias or user@hostname.")
    fs_push.add_argument("--destination", help="Destination relative path (default: source path).")
    fs_push.add_argument("--destination-mount", choices=mount_choices)
    fs_push.add_argument("--if-match", required=True, help="Destination SHA-256 or missing.")
    fs_push.add_argument("--remote-context-root", required=True)
    fs_push.add_argument("--remote-project", help="Registered project path for a v2 destination.")
    fs_push.add_argument(
        "--remote-common",
        action="store_true",
        help="Write to the shared common scope on a v2 destination (defaults to --common unless --remote-project is set).",
    )
    fs_push.add_argument("--remote-afs", default="afs", help="Remote AFS executable path.")
    fs_push.add_argument("--mkdirs", action="store_true")
    fs_push.add_argument("--json", action="store_true")
    fs_push.set_defaults(func=fs_push_command)

    fs_list = fs_sub.add_parser("list", help="List files in context.")
    add_context_args(fs_list)
    fs_list.add_argument("mount_type", choices=mount_choices, help="Mount type.")
    fs_list.add_argument("--relative", help="Subpath within mount.")
    fs_list.add_argument("--glob", action="append", help="Glob filter.")
    fs_list.add_argument("--max-depth", type=int, default=1, help="Max depth.")
    fs_list.add_argument("--json", action="store_true", help="Output JSON.")
    list_group = fs_list.add_mutually_exclusive_group()
    list_group.add_argument("--files-only", action="store_true", help="Only files.")
    list_group.add_argument("--dirs-only", action="store_true", help="Only dirs.")
    fs_list.set_defaults(func=fs_list_command)

    fs_info = fs_sub.add_parser("info", help="Show path metadata.")
    add_context_args(fs_info)
    fs_info.add_argument("mount_type", choices=mount_choices, help="Mount type.")
    fs_info.add_argument("relative_path", help="Path relative to mount root.")
    fs_info.add_argument("--json", action="store_true", help="Output JSON.")
    fs_info.set_defaults(func=fs_info_command)

    fs_delete = fs_sub.add_parser("delete", help="Delete a path from context.")
    add_context_args(fs_delete)
    fs_delete.add_argument("mount_type", choices=mount_choices, help="Mount type.")
    fs_delete.add_argument("relative_path", help="Path relative to mount root.")
    fs_delete.add_argument(
        "--recursive", action="store_true", help="Delete directories recursively."
    )
    fs_delete.add_argument("--json", action="store_true", help="Output JSON.")
    fs_delete.set_defaults(func=fs_delete_command)

    fs_move = fs_sub.add_parser("move", help="Move or rename a path in context.")
    add_context_args(fs_move)
    fs_move.add_argument(
        "source_mount_type", choices=mount_choices, help="Source mount type."
    )
    fs_move.add_argument("source_relative_path", help="Source path relative to mount root.")
    fs_move.add_argument(
        "destination_mount_type", choices=mount_choices, help="Destination mount type."
    )
    fs_move.add_argument(
        "destination_relative_path", help="Destination path relative to mount root."
    )
    fs_move.add_argument("--mkdirs", action="store_true", help="Create parent dirs.")
    fs_move.add_argument("--json", action="store_true", help="Output JSON.")
    fs_move.set_defaults(func=fs_move_command)


def _as_index_mount_type(mount_type: FileMountType) -> MountType | None:
    """Return the indexable legacy role for a file mount, if one exists."""

    if isinstance(mount_type, MountType):
        return mount_type
    try:
        return MountType(mount_type.value)
    except ValueError:
        return None
