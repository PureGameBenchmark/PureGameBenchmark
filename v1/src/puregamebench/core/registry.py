"""Dynamic plugin registry for PureGameBenchmark games."""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from types import ModuleType

from puregamebench.core.protocol import GamePlugin


def _can_zero_arg_construct(cls: type) -> bool:
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError):
        return False
    return all(
        param.default is not inspect.Parameter.empty
        or param.kind
        in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for param in sig.parameters.values()
    )


def _extract_plugin_from_module(module: ModuleType) -> GamePlugin | None:
    """Resolve a GamePlugin instance from a discovered game plugin module."""
    factory = getattr(module, "get_plugin", None)
    if callable(factory):
        plugin = factory()
        if isinstance(plugin, GamePlugin):
            return plugin

    plugin_obj = getattr(module, "PLUGIN", None)
    if plugin_obj is not None and isinstance(plugin_obj, GamePlugin):
        return plugin_obj

    for _, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ != module.__name__:
            continue
        if getattr(obj, "_is_protocol", False) or inspect.isabstract(obj):
            continue
        if all(
            callable(getattr(obj, attr, None))
            for attr in ("create_instance", "generate_puzzle", "verify_puzzle")
        ) and _can_zero_arg_construct(obj):
            instance = obj()
            if isinstance(instance, GamePlugin):
                return instance
    return None


class GameRegistry:
    """Registry mapping game IDs to GamePlugin implementations."""

    def __init__(self) -> None:
        self._plugins: dict[str, GamePlugin] = {}

    def register(self, plugin: GamePlugin) -> None:
        """Register a game plugin; raises ValueError on duplicate or empty game_id."""
        game_id = plugin.meta.id
        if not game_id:
            raise ValueError("Plugin meta.id must be a non-empty string.")
        if game_id in self._plugins:
            raise ValueError(f"Duplicate game plugin registration for {game_id!r}.")
        self._plugins[game_id] = plugin

    def get(self, game_id: str) -> GamePlugin:
        """Return the plugin registered under ``game_id`` or raise KeyError."""
        if game_id not in self._plugins:
            raise KeyError(f"Unknown game plugin: {game_id!r}")
        return self._plugins[game_id]

    def list_all(self) -> list[GamePlugin]:
        """Return all registered plugins ordered deterministically by (phase, id)."""
        return sorted(
            self._plugins.values(), key=lambda p: (p.meta.phase, p.meta.id)
        )

    def discover_builtins(self) -> GameRegistry:
        """Dynamically discover and register plugins under ``puregamebench.games``.

        No-ops cleanly when ``puregamebench.games`` is not yet present.
        """
        try:
            games_pkg = importlib.import_module("puregamebench.games")
        except ModuleNotFoundError as exc:
            if exc.name in ("puregamebench.games", "puregamebench"):
                return self
            raise

        pkg_path = getattr(games_pkg, "__path__", None)
        if not pkg_path:
            return self

        for mod_info in pkgutil.iter_modules(pkg_path):
            if mod_info.name.startswith("_"):
                continue
            plugin_mod_name = f"puregamebench.games.{mod_info.name}.plugin"
            pkg_mod_name = f"puregamebench.games.{mod_info.name}"
            try:
                module = importlib.import_module(plugin_mod_name)
            except ModuleNotFoundError as exc:
                if exc.name != plugin_mod_name:
                    raise
                module = importlib.import_module(pkg_mod_name)

            plugin = _extract_plugin_from_module(module)
            if plugin is None:
                continue
            existing = self._plugins.get(plugin.meta.id)
            if existing is not None and type(existing) is type(plugin):
                continue
            self.register(plugin)

        return self

    def __contains__(self, game_id: str) -> bool:
        return game_id in self._plugins

    def __len__(self) -> int:
        return len(self._plugins)
