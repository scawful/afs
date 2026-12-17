"""Frozen MCP tool catalog for agent-facing defaults.

The slim catalog is the product surface for modern agents. Growing it requires
an explicit CHANGELOG note and an update to ``FROZEN_SLIM_MCP_TOOLS``.
"""

from __future__ import annotations

import os

from ..feature_gates import FeatureName, feature_enabled

MCP_TOOL_CATALOG_ENV = "AFS_MCP_TOOL_CATALOG"
FULL_MCP_TOOL_CATALOG_VALUES = frozenset({"all", "full", "legacy"})

# Deprecated compatibility aliases kept callable by name for 1 release,
# but omitted from default and full ``tools/list`` listings.
HIDDEN_ALIAS_MCP_TOOLS = frozenset(
    {
        "fs.read",
        "fs.write",
        "fs.delete",
        "fs.move",
        "fs.list",
        "hivemind.send",
        "hivemind.read",
        "hivemind.subscribe",
        "hivemind.unsubscribe",
        "hivemind.reap",
        "hivemind.cleanup",
    }
)

# Context tools always listed even when catalog markers are missing on aliases.
DEFAULT_MCP_TOOL_CATALOG = frozenset(
    {
        "context.status",
        "context.query",
        "context.read",
        "context.list",
        "context.write",
    }
)

# Exact Oracle-hot / coordinator slim surface. CI asserts tools/list matches this.
FROZEN_SLIM_MCP_TOOLS = frozenset(
    {
        *DEFAULT_MCP_TOOL_CATALOG,
        "messages.send",
        "messages.read",
        "messages.ack",
        "note.create",
        "note.read",
        "note.list",
        "skill.match",
        "skill.read",
        "handoff.create",
        "handoff.read",
        "handoff.list",
        "handoff.ack",
        "handoff.agree",
        "approvals.list",
        "task.list",
        "coord.status",
        "claim.acquire",
        "claim.release",
        "claim.list",
        "work.ready",
        "work.claim",
        "work.update",
        "afs.discover",
    }
)


def feature_for_mcp_tool(tool_name: str) -> FeatureName | None:
    """Return the optional feature gate controlling *tool_name*, if any."""
    if tool_name == "training" or tool_name.startswith("training."):
        return "training"
    if tool_name == "embeddings" or tool_name.startswith("embeddings."):
        return "embeddings"
    return None


def is_mcp_tool_feature_enabled(tool_name: str) -> bool:
    """Return False when *tool_name* belongs to a disabled optional feature."""
    feature = feature_for_mcp_tool(tool_name)
    if feature is None:
        return True
    return feature_enabled(feature)


def is_listed_in_catalog(
    tool_name: str,
    *,
    slim: bool = False,
    hidden: bool = False,
) -> bool:
    """Use the same discovery rule for listing and calling extension tools."""
    if hidden or tool_name in HIDDEN_ALIAS_MCP_TOOLS:
        return False
    if not is_mcp_tool_feature_enabled(tool_name):
        return False
    catalog = os.environ.get(MCP_TOOL_CATALOG_ENV, "slim").strip().lower()
    if catalog in FULL_MCP_TOOL_CATALOG_VALUES:
        return True
    if catalog == "core":
        return tool_name in DEFAULT_MCP_TOOL_CATALOG
    return slim or tool_name in DEFAULT_MCP_TOOL_CATALOG

FS_DEPRECATION_SUFFIX = (
    " Deprecated alias of the matching `context.*` tool; scheduled for removal in 0.3."
)

LEGACY_SEARCH_DEPRECATION = (
    " Legacy unscoped retrieval; prefer `context.query` (or scoped `context.search`). "
    "Unavailable for context v2 namespaces."
)
