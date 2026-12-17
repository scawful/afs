"""CLI commands for AFS response-schema validation.

These close the loop the response schemas were built for: they are advertised to
models but were never checked. `afs schema validate` lets a post-turn hook (or an
agent) validate structured output and get a concrete correction message back.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ..protocols.canonical_json import strict_json_loads
from ..response_schemas import (
    build_schema_correction,
    get_response_schema,
    list_response_schema_names,
    validate_structured_response,
    verify_human_intent_preserved,
)


def schema_list_command(args: argparse.Namespace) -> int:
    names = list_response_schema_names()
    if getattr(args, "json", False):
        print(json.dumps(names, indent=2))
        return 0
    for name in names:
        print(name)
    return 0


def schema_show_command(args: argparse.Namespace) -> int:
    try:
        schema = get_response_schema(args.name)
    except KeyError:
        print(
            f"unknown schema: {args.name!r}; known: "
            + ", ".join(list_response_schema_names()),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(schema, indent=2))
    return 0


def _read_response_text(args: argparse.Namespace) -> str:
    text = getattr(args, "text", None)
    if text is not None:
        return text
    file_arg = getattr(args, "file", None)
    if file_arg and file_arg != "-":
        return Path(file_arg).expanduser().read_text(encoding="utf-8")
    # Default: read the response from stdin (how a post-turn hook pipes it in).
    binary_stream = getattr(sys.stdin, "buffer", None)
    if binary_stream is None:
        return sys.stdin.read()
    return binary_stream.read().decode("utf-8")


def _resolve_schema_name(args: argparse.Namespace) -> tuple[str, str]:
    """Return ``(schema_name, error)``. Resolves --schema directly or --workflow.

    Workflow resolution lets a post-turn hook validate against the right schema
    without knowing the workflow->schema mapping (it mirrors what the session
    prompt already recommended).
    """
    schema = getattr(args, "schema", None)
    if schema:
        return schema, ""
    workflow = getattr(args, "workflow", None)
    if workflow:
        from ..verification import recommended_structured_schema

        return recommended_structured_schema(workflow), ""
    return "", "one of --schema or --workflow is required"


def schema_validate_command(args: argparse.Namespace) -> int:
    """Validate a structured response; exit 0 if valid, 1 if not, 2 on bad usage."""
    schema_name, resolve_error = _resolve_schema_name(args)
    if resolve_error:
        print(resolve_error, file=sys.stderr)
        return 2

    known = set(list_response_schema_names())
    if schema_name not in known:
        print(
            f"unknown schema: {schema_name!r}; known: " + ", ".join(sorted(known)),
            file=sys.stderr,
        )
        return 2

    try:
        response_text = _read_response_text(args)
    except UnicodeError as exc:
        print(f"response input is not valid UTF-8: {exc}", file=sys.stderr)
        return 2
    result = validate_structured_response(schema_name, response_text)

    intent_violations: list[str] = []
    skeleton_arg = getattr(args, "skeleton", None)
    if skeleton_arg:
        try:
            skeleton_text = Path(skeleton_arg).expanduser().read_text(encoding="utf-8")
        except OSError as exc:
            print(f"cannot read skeleton: {exc}", file=sys.stderr)
            return 2
        # The skeleton is a trust anchor: parse it at least as strictly as the
        # response it verifies — no fence extraction or repairs, no duplicate
        # object keys (first key shown, last key verified), no NaN/Infinity —
        # so that what is verified is exactly what the human wrote.
        try:
            skeleton = strict_json_loads(skeleton_text)
        except ValueError as exc:
            print(f"invalid skeleton: {exc}", file=sys.stderr)
            return 2
        if not isinstance(skeleton, dict):
            print("invalid skeleton: must be a JSON object", file=sys.stderr)
            return 2
        intent_violations = verify_human_intent_preserved(skeleton, result.parsed)

    valid = result.valid and not intent_violations
    correction_parts = [build_schema_correction(result)]
    if intent_violations:
        correction_parts.append(
            "Restore the human-authored `human_intent` section exactly as supplied "
            "in the skeleton:\n"
            + "\n".join(f"- {violation}" for violation in intent_violations)
        )
    correction = "\n".join(part for part in correction_parts if part)
    if getattr(args, "json", False):
        payload = result.to_dict()
        payload["valid"] = valid
        payload["human_intent_violations"] = intent_violations
        payload["correction"] = correction
        print(json.dumps(payload, indent=2))
    elif valid:
        print(f"valid: response matches `{schema_name}`")
    else:
        if correction:
            print(correction)

    return 0 if valid else 1


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple, set, frozenset, range)):
        return [_json_safe(item) for item in value]
    return str(value)


def _action_type_name(action: argparse.Action) -> str:
    if isinstance(
        action,
        (
            argparse._StoreTrueAction,
            argparse._StoreFalseAction,
            argparse._StoreConstAction,
            argparse.BooleanOptionalAction,
        ),
    ):
        return "boolean"
    if isinstance(action, argparse._CountAction):
        return "integer"
    if isinstance(action, argparse._AppendAction):
        return "array"
    if action.type is int:
        return "integer"
    if action.type is float:
        return "number"
    if action.type is bool:
        return "boolean"
    return "string"


def _describe_parser(
    parser: argparse.ArgumentParser, command_path: list[str]
) -> dict[str, Any]:
    positionals: list[dict[str, Any]] = []
    options: list[dict[str, Any]] = []
    subcommands: list[str] = []
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse._SubParsersAction):
            subcommands = sorted(action.choices.keys())
            continue
        help_text = (
            ""
            if action.help in (None, argparse.SUPPRESS)
            else str(action.help).strip()
        )
        entry: dict[str, Any] = {
            "dest": action.dest,
            "type": _action_type_name(action),
            "required": bool(action.required) if action.option_strings else (
                action.nargs not in ("?", "*")
            ),
            "help": help_text,
        }
        if action.default is not argparse.SUPPRESS:
            entry["default"] = _json_safe(action.default)
        if action.choices is not None:
            entry["choices"] = _json_safe(action.choices)
        if action.nargs is not None:
            entry["nargs"] = _json_safe(action.nargs)
        if action.option_strings:
            entry["flags"] = list(action.option_strings)
            options.append(entry)
        else:
            positionals.append(entry)
    return {
        "command": " ".join(command_path),
        "usage": parser.format_usage().strip(),
        "description": (parser.description or "").strip(),
        "positionals": positionals,
        "options": options,
        "subcommands": subcommands,
    }


def schema_command_command(args: argparse.Namespace) -> int:
    """Emit a compact JSON description of a CLI command's argparse interface."""
    from . import _COMMAND_TO_REGISTRAR, build_parser

    tokens = [str(tok).strip() for tok in (args.command_path or ()) if str(tok).strip()]
    if not tokens:
        print("command name is required", file=sys.stderr)
        return 2
    root_name = tokens[0]
    parser = (
        build_parser(command=root_name)
        if root_name in _COMMAND_TO_REGISTRAR
        else build_parser()
    )
    current: argparse.ArgumentParser = parser
    resolved: list[str] = []
    for token in tokens:
        sub_action = next(
            (
                action
                for action in current._actions
                if isinstance(action, argparse._SubParsersAction)
            ),
            None,
        )
        if sub_action is None or token not in sub_action.choices:
            path_text = " ".join(resolved) or "afs"
            print(f"unknown subcommand {token!r} under `{path_text}`", file=sys.stderr)
            return 2
        current = sub_action.choices[token]
        resolved.append(token)
    print(json.dumps(_describe_parser(current, resolved), indent=2))
    return 0


def register_parsers(subparsers: argparse._SubParsersAction) -> None:
    schema_parser = subparsers.add_parser(
        "schema", help="Inspect and validate AFS structured-response schemas."
    )
    schema_sub = schema_parser.add_subparsers(dest="schema_command")

    list_parser = schema_sub.add_parser("list", help="List response schema names.")
    list_parser.add_argument("--json", action="store_true", help="Output JSON.")
    list_parser.set_defaults(func=schema_list_command)

    show_parser = schema_sub.add_parser("show", help="Print a response schema as JSON.")
    show_parser.add_argument("name", help="Schema name (see `afs schema list`).")
    show_parser.set_defaults(func=schema_show_command)

    command_parser = schema_sub.add_parser(
        "command",
        help="Emit compact JSON schema for a CLI command's flags and subcommands.",
    )
    command_parser.add_argument(
        "command_path",
        nargs="+",
        metavar="CMD",
        help="Command path (e.g. `query` or `tasks ready`).",
    )
    command_parser.set_defaults(func=schema_command_command)

    validate_parser = schema_sub.add_parser(
        "validate",
        help="Validate a structured response against a schema (exit 1 on mismatch).",
    )
    target = validate_parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--schema", help="Schema name to validate against.")
    target.add_argument(
        "--workflow",
        help="Resolve the schema from a workflow (e.g. edit_fast, review_deep).",
    )
    source = validate_parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Response text to validate (inline).")
    source.add_argument(
        "--file", help="Read response from a file ('-' or omitted reads stdin)."
    )
    validate_parser.add_argument(
        "--skeleton",
        help="Human-authored skeleton plan (JSON file); fails validation if "
        "the response modified or authored its human_intent section.",
    )
    validate_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the full validation result (with correction) as JSON.",
    )
    validate_parser.set_defaults(func=schema_validate_command)
