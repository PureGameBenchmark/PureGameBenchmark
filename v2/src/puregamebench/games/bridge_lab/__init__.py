"""Bridge Lab structural engineering puzzle plugin."""
from __future__ import annotations

from puregamebench.games.bridge_lab.engine import AnalysisResult, analyze_bridge, validate_design
from puregamebench.games.bridge_lab.plugin import (
    PLUGIN,
    BridgeLabInstance,
    BridgeLabPlugin,
    get_plugin,
)

__all__ = [
    "AnalysisResult",
    "BridgeLabInstance",
    "BridgeLabPlugin",
    "PLUGIN",
    "analyze_bridge",
    "get_plugin",
    "validate_design",
]
