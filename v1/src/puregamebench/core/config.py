"""Config loading and model selection helpers for PureGameBenchmark."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import re

import yaml

from puregamebench.core.paths import resolve_paths

logger = logging.getLogger(__name__)

_ENV_VAR_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MODEL_ALIAS_RE = re.compile(r"^(.+?)\s*\(([^()]+)\)\s*$")

EFFORT_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh", "max")
THINKING_PROFILES: tuple[str, ...] = ("none", *EFFORT_LEVELS)


def normalize_thinking_profile(
    thinking: object = None,
    effort: object = None,
    *,
    source: str | Path = "config",
) -> str:
    """Resolve optional ``thinking`` + ``effort`` fields into a canonical thinking profile."""
    norm_effort: str | None = None
    if effort is not None:
        if isinstance(effort, bool) or not isinstance(effort, str):
            raise ValueError(
                f"Invalid effort in {source!r}: expected one of {EFFORT_LEVELS}, got {effort!r}"
            )
        norm_effort = effort.strip().lower()
        if norm_effort not in EFFORT_LEVELS:
            raise ValueError(
                f"Invalid effort in {source!r}: expected one of {EFFORT_LEVELS}, got {effort!r}"
            )

    if thinking is None:
        return norm_effort or "max"
    if isinstance(thinking, bool):
        if not thinking:
            if norm_effort is not None:
                raise ValueError(
                    f"Conflicting thinking=false and effort={norm_effort!r} in {source!r}."
                )
            return "none"
        return norm_effort or "max"
    if not isinstance(thinking, str):
        raise ValueError(
            f"Invalid thinking in {source!r}: expected one of {THINKING_PROFILES}, got {thinking!r}"
        )
    norm_thinking = thinking.strip().lower()
    if norm_thinking not in THINKING_PROFILES:
        raise ValueError(
            f"Invalid thinking in {source!r}: expected one of {THINKING_PROFILES}, got {thinking!r}"
        )
    if norm_effort is not None:
        if norm_thinking == "none":
            raise ValueError(
                f"Conflicting thinking='none' and effort={norm_effort!r} in {source!r}."
            )
        if norm_thinking != norm_effort:
            raise ValueError(
                f"Conflicting thinking={norm_thinking!r} and effort={norm_effort!r} in {source!r}."
            )
        return norm_effort
    return norm_thinking


def sanitize_filename(name: str) -> str:
    """Convert an arbitrary identifier (e.g. 'org/model:latest') into a safe path segment."""
    cleaned = _SAFE_FILENAME_RE.sub("_", str(name).strip()).strip("._")
    return cleaned or "unnamed"


@dataclass
class ModelConfig:
    """Configuration for a single LLM endpoint and reasoning profile."""

    llm_model: str
    llm_base_url: str
    llm_auth_token: str
    llm_type: str  # "openai_completion" | "anthropic_message" | "openai_response"
    thinking: str = "max"  # "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
    max_output_tokens: int | None = None
    max_context_tokens: int | None = None
    llm_prov: str | None = None
    llm_price: str | None = None
    input_price_per_1m: float | None = None
    output_price_per_1m: float | None = None


def _split_model_tokens(raw: str) -> list[str]:
    """Split a comma-separated ``llm_model`` string while ignoring commas inside parentheses."""
    tokens: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")" and depth > 0:
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                tokens.append(tok)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        tokens.append(tail)
    return tokens


def parse_model_entries(raw: str) -> list[tuple[str, tuple[str, ...]]]:
    """Parse ``llm_model`` into ``(real_model, aliases)`` pairs.

    Supports trailing parenthesized aliases such as
    ``deepseek-ai/DeepSeek-V4.1-Flash(deepseek-flash)`` as well as comma-separated lists.
    """
    entries: list[tuple[str, tuple[str, ...]]] = []
    for tok in _split_model_tokens(raw):
        m = _MODEL_ALIAS_RE.fullmatch(tok)
        if m:
            real_name = m.group(1).strip()
            aliases = tuple(a.strip() for a in m.group(2).split(",") if a.strip())
            if real_name and aliases:
                entries.append((real_name, aliases))
                continue
        entries.append((tok, ()))
    return entries


def parse_module_mode(s: str | None) -> dict[str, str]:
    """Parse colon-separated key:value pairs into a dict."""
    if not s:
        return {}
    parts = s.split(":")
    if len(parts) % 2 != 0:
        raise ValueError(
            f"--module_mode must be colon-separated key:value pairs, got: {s!r}\n"
            "Example: mode:3:level:2x01,2x03"
        )
    return dict(zip(parts[0::2], parts[1::2]))


def _resolve_auth_token(raw: str | None) -> str:
    """Resolve an auth token from an environment variable if applicable.

    Supports ``${ENV_VAR}`` syntax (resolved via ``os.environ``; warns and
    returns ``""`` if unset) as well as bare environment variable names
    present in ``os.environ`` (otherwise returned as-is for literal keys).
    """
    if raw is None:
        return ""
    value = str(raw).strip()
    if not value:
        return ""
    m = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", value)
    if m:
        var_name = m.group(1)
        if var_name not in os.environ:
            logger.warning(
                "Environment variable %s referenced in config is not set.", var_name
            )
            return ""
        return os.environ[var_name]
    if _ENV_VAR_RE.fullmatch(value) and value in os.environ:
        return os.environ[value]
    return value


def _parse_optional_positive_int(
    raw: object, field_name: str, path: str | Path
) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(
            f"Invalid {field_name} in {path!r}: expected positive integer, got {raw!r}"
        )
    return raw


def parse_price_entries(
    raw: object,
    *,
    model_count: int | None = None,
    source: str | Path = "config",
) -> list[tuple[float, float]]:
    """Parse ``llm_price`` (USD per 1M input/output tokens) into ``(in_price, out_price)`` pairs.

    Supports single ``0.15/0.60`` or comma-separated positional pairs ``4/20,8/20,2/10``.
    When ``model_count`` is given and prices are present, either ``1`` shared pair or
    exactly ``model_count`` positional pairs must be supplied.
    """
    if raw is None:
        return []
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(
            f"Invalid llm_price in {source!r}: expected '<in>/<out>' string, got {raw!r}"
        )
    cleaned = raw.strip()
    if not cleaned:
        return []
    pairs: list[tuple[float, float]] = []
    for item in cleaned.split(","):
        tok = item.strip()
        parts = tok.split("/")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(
                f"Invalid llm_price token {tok!r} in {source!r}: expected '<input>/<output>' (USD per 1M tokens)."
            )
        try:
            in_p = float(parts[0].strip())
            out_p = float(parts[1].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid llm_price token {tok!r} in {source!r}: prices must be numeric."
            ) from exc
        if not (math.isfinite(in_p) and math.isfinite(out_p)) or in_p < 0 or out_p < 0:
            raise ValueError(
                f"Invalid llm_price token {tok!r} in {source!r}: prices must be finite non-negative numbers."
            )
        pairs.append((in_p, out_p))
    if model_count is not None and len(pairs) not in (1, model_count):
        raise ValueError(
            f"Invalid llm_price in {source!r}: got {len(pairs)} price pair(s) for {model_count} model(s)."
        )
    return pairs


def resolve_model_price(
    cfg: ModelConfig,
    idx: int,
    model_count: int,
) -> tuple[float | None, float | None]:
    """Return ``(input_price_per_1m, output_price_per_1m)`` for the ``idx``-th model in ``cfg``."""
    if cfg.llm_price:
        prices = parse_price_entries(cfg.llm_price, model_count=model_count)
        if len(prices) == model_count:
            return prices[idx]
        if len(prices) == 1:
            return prices[0]
    return (cfg.input_price_per_1m, cfg.output_price_per_1m)


def _apply_resolved_model(
    cfg: ModelConfig,
    real_name: str,
    idx: int,
    model_count: int,
) -> ModelConfig:
    new_cfg = copy.copy(cfg)
    new_cfg.llm_model = real_name
    in_p, out_p = resolve_model_price(cfg, idx, model_count)
    new_cfg.input_price_per_1m = in_p
    new_cfg.output_price_per_1m = out_p
    if in_p is not None and out_p is not None:
        new_cfg.llm_price = f"{in_p:g}/{out_p:g}"
    return new_cfg


def compute_token_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_price_per_1m: float | None,
    output_price_per_1m: float | None,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(input_cost_usd, output_cost_usd, total_cost_usd)`` for token usage, or Nones."""
    if input_price_per_1m is None or output_price_per_1m is None:
        return (None, None, None)
    in_cost = max(0, int(input_tokens)) * float(input_price_per_1m) / 1_000_000.0
    out_cost = max(0, int(output_tokens)) * float(output_price_per_1m) / 1_000_000.0
    return (round(in_cost, 6), round(out_cost, 6), round(in_cost + out_cost, 6))


def build_model_price_map(
    all_models: list[ModelConfig],
    prov: str | None = None,
) -> dict[str, tuple[float, float]]:
    """Map model real names (and aliases) to ``(in_price, out_price)`` using first-match order."""
    target_prov = prov.strip() if isinstance(prov, str) else None
    if target_prov == "":
        target_prov = None
    price_map: dict[str, tuple[float, float]] = {}
    for cfg in all_models:
        if target_prov is not None and cfg.llm_prov != target_prov:
            continue
        entries = parse_model_entries(cfg.llm_model)
        if not entries:
            continue
        for idx, (real_name, aliases) in enumerate(entries):
            in_p, out_p = resolve_model_price(cfg, idx, len(entries))
            if in_p is None or out_p is None:
                continue
            price_map.setdefault(real_name, (in_p, out_p))
            for alias in aliases:
                price_map.setdefault(alias, (in_p, out_p))
    return price_map


def _parse_optional_str(
    raw: object, field_name: str, path: str | Path
) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(
            f"Invalid {field_name} in {path!r}: expected string, got {raw!r}"
        )
    cleaned = raw.strip()
    return cleaned or None


def load_models(path: str | Path | None = None) -> list[ModelConfig]:
    """Read a YAML file of model entries and return a list of ModelConfig."""
    cfg_path = Path(path) if path is not None else resolve_paths().config_path
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(
            f"Config file {cfg_path!r} must contain a YAML list of model entries."
        )
    models: list[ModelConfig] = []
    for entry in data:
        if not isinstance(entry, dict):
            raise ValueError(
                f"Invalid model entry in {cfg_path!r}: expected mapping, got {type(entry).__name__}"
            )
        raw_model = entry["llm_model"]
        model_entries = parse_model_entries(str(raw_model))
        raw_price = _parse_optional_str(entry.get("llm_price"), "llm_price", cfg_path)
        parsed_prices = parse_price_entries(
            raw_price,
            model_count=len(model_entries) or None,
            source=cfg_path,
        )
        single_in: float | None = None
        single_out: float | None = None
        if len(model_entries) == 1 and len(parsed_prices) == 1:
            single_in, single_out = parsed_prices[0]
        models.append(
            ModelConfig(
                llm_model=raw_model,
                llm_base_url=entry["llm_base_url"],
                llm_auth_token=_resolve_auth_token(entry.get("llm_auth_token")),
                llm_type=entry["llm_type"],
                thinking=normalize_thinking_profile(
                    entry.get("thinking"), entry.get("effort"), source=cfg_path
                ),
                max_output_tokens=_parse_optional_positive_int(
                    entry.get("max_output_tokens"), "max_output_tokens", cfg_path
                ),
                max_context_tokens=_parse_optional_positive_int(
                    entry.get("max_context_tokens"), "max_context_tokens", cfg_path
                ),
                llm_prov=_parse_optional_str(
                    entry.get("llm_prov"), "llm_prov", cfg_path
                ),
                llm_price=raw_price,
                input_price_per_1m=single_in,
                output_price_per_1m=single_out,
            )
        )
    return models


def _find_matching_model(
    candidates: list[ModelConfig],
    name: str,
) -> ModelConfig | None:
    for cfg in candidates:
        entries = parse_model_entries(cfg.llm_model)
        for idx, (real_name, aliases) in enumerate(entries):
            if name == real_name or name in aliases:
                return _apply_resolved_model(cfg, real_name, idx, len(entries))
    return None


def filter_models(
    all_models: list[ModelConfig],
    requested: list[str],
) -> list[ModelConfig]:
    """Return configs to run, resolving ``real(alias)`` names, comma lists, and inline ``model@prov``."""
    if requested:
        result: list[ModelConfig] = []
        for raw_name in requested:
            name = raw_name.strip()
            # First try exact match so literal model IDs containing '@' (e.g. Vertex snapshots) work.
            matched_cfg = _find_matching_model(all_models, name)
            if matched_cfg is not None:
                result.append(matched_cfg)
                continue
            if "@" in name:
                model_part, prov_part = name.rsplit("@", 1)
                model_part = model_part.strip()
                prov_part = prov_part.strip()
                if not model_part or not prov_part:
                    raise SystemExit(
                        f"Error: invalid model selector {raw_name!r}: expected 'model' or 'model@prov'."
                    )
                prov_candidates = [cfg for cfg in all_models if cfg.llm_prov == prov_part]
                matched_cfg = _find_matching_model(prov_candidates, model_part)
                if matched_cfg is None:
                    raise SystemExit(
                        f"Error: model not found: {model_part!r} for provider {prov_part!r}. "
                        "Please edit config.yaml to add the new model."
                    )
                result.append(matched_cfg)
                continue
            raise SystemExit(
                f"Error: model not found: {name!r}. "
                "Please edit config.yaml to add the new model."
            )
        return result

    defaults: list[ModelConfig] = []
    for cfg in all_models:
        entries = parse_model_entries(cfg.llm_model)
        if len(entries) == 1:
            defaults.append(_apply_resolved_model(cfg, entries[0][0], 0, 1))
    return defaults
