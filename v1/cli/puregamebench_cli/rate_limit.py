"""Reset-time parsing and wait-plan computation for CLI quota/rate-limit recovery."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
import math
import re
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# Common timezone abbreviations mapped to fixed UTC offsets when IANA names are absent.
_TZ_ABBREV_OFFSETS_HOURS: dict[str, float] = {
    "UTC": 0.0,
    "GMT": 0.0,
    "Z": 0.0,
    "EST": -5.0,
    "EDT": -4.0,
    "CST": -6.0,
    "CDT": -5.0,
    "MST": -7.0,
    "MDT": -6.0,
    "PST": -8.0,
    "PDT": -7.0,
    "CET": 1.0,
    "CEST": 2.0,
    "BST": 1.0,
    "IST": 5.5,
    "JST": 9.0,
    "KST": 9.0,
    "HKT": 8.0,
    "SGT": 8.0,
    "AEST": 10.0,
    "AEDT": 11.0,
}

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_UNIT_SECONDS: dict[str, float] = {
    "ms": 0.001,
    "msec": 0.001,
    "msecs": 0.001,
    "millisecond": 0.001,
    "milliseconds": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}

_PIPE_EPOCH_RE = re.compile(
    r"(?:limit(?:\s+reached|\s+exceeded)?|rate[_ -]?limit)[^|\r\n]{0,40}\|\s*(\d{10,13})\b",
    re.IGNORECASE,
)

_KV_EPOCH_RE = re.compile(
    r"""(?:"?(?:resets?_at|resetsAt|resetAt)"?\s*[:=]\s*"?(\d{10,13}(?:\.\d+)?)"?)""",
    re.IGNORECASE,
)

_KV_RETRY_MS_RE = re.compile(
    r"""(?:"?(?:retry[-_ ]?after[-_ ]?ms|retryAfterMs|resets?[-_ ]?in[-_ ]?ms)"?\s*[:=]\s*"?(\d+(?:\.\d+)?)"?)""",
    re.IGNORECASE,
)

_KV_RETRY_SEC_RE = re.compile(
    r"""(?:"?(?:resets?[-_ ]?in[-_ ]?seconds?|resetsInSeconds|retry[-_ ]?after|retryAfter)"?\s*[:=]\s*"?(\d+(?:\.\d+)?)"?)""",
    re.IGNORECASE,
)

_ISO_TS_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2}|\s*(?:UTC|GMT))?)\b",
    re.IGNORECASE,
)

_DURATION_PART = (
    r"\d+(?:\.\d+)?\s*"
    r"(?:milliseconds?|msecs?|ms|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b"
)

_RELATIVE_TRIGGER_RE = re.compile(
    r"(?:try\s+again|retry|resets?|wait|available|resume|back|cooldown)\s+"
    r"(?:(?:in|after|for)\s+)?"
    rf"((?:{_DURATION_PART}(?:\s*(?:,\s*and|and|,)\s*|\s+)?)+)",
    re.IGNORECASE,
)

_DURATION_PART_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(milliseconds?|msecs?|ms|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b",
    re.IGNORECASE,
)

_MONTH_NAMES_PAT = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)

_TZ_OPT_PAT = r"(?:\s*\(\s*(?P<tz_paren>[A-Za-z0-9_/+:.\-]+)\s*\)|\s+(?P<tz_bare>UTC|GMT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|CET|CEST|BST|IST|JST|KST|HKT|SGT|AEST|AEDT)\b)?"

_TZ_OFFSET_RE = re.compile(
    r"^(?:UTC|GMT)\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?$", re.IGNORECASE
)

_ABS_DATE_TIME_RE = re.compile(
    r"(?:resets?|try\s+again|retry|until|available|resume)\s*"
    r"(?:(?:at|on)\s+)?"
    rf"(?P<month>{_MONTH_NAMES_PAT})\.?\s+"
    r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
    r"(?:,?\s*(?P<year>\d{4}))?"
    r"(?:,?\s*(?:at\s+)?)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?(?::(?P<second>\d{2}))?\s*(?P<ampm>a\.?m\.?|p\.?m\.?)?"
    + _TZ_OPT_PAT,
    re.IGNORECASE,
)

_ABS_CLOCK_RE = re.compile(
    r"(?:resets?|try\s+again|retry|until|available|resume)\s*"
    r"(?:(?:at)\s+)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?(?::(?P<second>\d{2}))?\s*"
    r"(?P<ampm>a\.?m\.?|p\.?m\.?)?"
    + _TZ_OPT_PAT,
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ResetHint:
    """Parsed quota or rate-limit reset timing hint."""

    delay_sec: float
    reset_at: datetime
    is_absolute: bool
    source: str
    raw_match: str = ""


@dataclass(frozen=True)
class LimitWaitPlan:
    """Decision on whether to sleep and retry a rate-limited/quota-exhausted level."""

    should_wait: bool
    wait_sec: float = 0.0
    reset_at: datetime | None = None
    source: str = ""
    skip_reason: str = ""


def format_wait_duration(seconds: float) -> str:
    """Format a wait duration into a compact human-readable string."""
    total = max(0, int(math.ceil(seconds)))
    if total < 60:
        if seconds < 10.0 and seconds != float(int(seconds)):
            return f"{seconds:.1f}s"
        return f"{total}s"
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs and not days:
        parts.append(f"{secs}s")
    return " ".join(parts) or "0s"


def _resolve_tz(tz_name: str | None) -> tzinfo:
    if tz_name:
        clean = tz_name.strip()
        upper = clean.upper()
        if upper in _TZ_ABBREV_OFFSETS_HOURS:
            return timezone(timedelta(hours=_TZ_ABBREV_OFFSETS_HOURS[upper]))
        m_off = _TZ_OFFSET_RE.match(clean)
        if m_off:
            sign = 1 if m_off.group(1) == "+" else -1
            hrs = int(m_off.group(2))
            mins = int(m_off.group(3) or "0")
            if hrs <= 14 and mins <= 59:
                return timezone(timedelta(hours=sign * hrs, minutes=sign * mins))
        try:
            return ZoneInfo(clean)
        except (ZoneInfoNotFoundError, ValueError, KeyError):
            pass
    local_tz = datetime.now().astimezone().tzinfo
    return local_tz if local_tz is not None else timezone.utc


def parse_reset_epoch_value(raw: Any) -> float | None:
    """Parse an epoch timestamp (seconds or ms) or ISO-8601 string into UTC epoch seconds."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val <= 0:
            return None
        if val >= 1e12:
            return val / 1000.0
        if val >= 1_000_000_000.0:
            return val
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            num = float(s)
        except ValueError:
            num = None
        if num is not None:
            return parse_reset_epoch_value(num)
        iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
        iso = re.sub(r"\s+(?:UTC|GMT)$", "+00:00", iso, flags=re.IGNORECASE)
        try:
            dt = datetime.fromisoformat(iso)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


def parse_retry_after_value(raw: Any, *, unit_ms: bool = False) -> float | None:
    """Parse a positive relative retry delay into seconds."""
    if raw is None or isinstance(raw, bool):
        return None
    val: float | None = None
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        if s:
            try:
                val = float(s)
            except ValueError:
                val = None
    if val is None or not math.isfinite(val) or val < 0:
        return None
    return val / 1000.0 if unit_ms else val


def extract_structured_reset_fields(obj: Any) -> tuple[float | None, float | None]:
    """Extract ``(reset_at_epoch_sec, retry_after_sec)`` from structured error/event dicts."""
    reset_at: float | None = None
    retry_after: float | None = None
    visited: set[int] = set()

    def _walk(node: Any, depth: int) -> None:
        nonlocal reset_at, retry_after
        if depth > 4 or not isinstance(node, Mapping):
            return
        oid = id(node)
        if oid in visited:
            return
        visited.add(oid)

        for key in ("resets_at", "resetsAt", "reset_at", "resetAt"):
            if key in node:
                ts = parse_reset_epoch_value(node.get(key))
                if ts is not None and (reset_at is None or ts > reset_at):
                    reset_at = ts

        for key in ("resets_in_seconds", "resetsInSeconds", "retry_after", "retryAfter", "retry_after_seconds"):
            if key in node:
                sec = parse_retry_after_value(node.get(key), unit_ms=False)
                if sec is not None and (retry_after is None or sec > retry_after):
                    retry_after = sec

        for key in ("retry_after_ms", "retryAfterMs", "resets_in_ms"):
            if key in node:
                sec = parse_retry_after_value(node.get(key), unit_ms=True)
                if sec is not None and (retry_after is None or sec > retry_after):
                    retry_after = sec

        for nested_key in ("error", "rate_limit_info", "rate_limits", "details", "data"):
            child = node.get(nested_key)
            if isinstance(child, Mapping):
                _walk(child, depth + 1)

    _walk(obj, 0)
    return reset_at, retry_after


def _parse_clock_components(
    hour_raw: str,
    minute_raw: str | None,
    second_raw: str | None,
    ampm_raw: str | None,
) -> tuple[int, int, int] | None:
    hour = int(hour_raw)
    minute = int(minute_raw) if minute_raw is not None else 0
    second = int(second_raw) if second_raw is not None else 0
    if minute > 59 or second > 59:
        return None
    if ampm_raw:
        ampm = ampm_raw.replace(".", "").lower()
        if hour < 1 or hour > 12:
            return None
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
    else:
        if hour > 23:
            return None
        # Bare single integer without `:mm` and without am/pm is too ambiguous (e.g. "retry 3")
        if minute_raw is None:
            return None
    return hour, minute, second


def parse_reset_time_from_text(
    text: str, *, now: datetime | None = None
) -> ResetHint | None:
    """Parse a quota/rate-limit reset time or retry delay from CLI error text.

    Supports Claude Code CLI, Codex CLI, Anthropic API, and OpenAI API messages
    while avoiding false positives on window labels such as ``"5-hour limit"``.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_epoch = now_utc.timestamp()

    # 1. Pipe-delimited epoch timestamp (e.g. "Claude AI usage limit reached|1765930000")
    m = _PIPE_EPOCH_RE.search(raw)
    if m:
        ts = parse_reset_epoch_value(m.group(1))
        if ts is not None:
            return ResetHint(
                delay_sec=max(0.0, ts - now_epoch),
                reset_at=datetime.fromtimestamp(ts, tz=timezone.utc),
                is_absolute=True,
                source="text_epoch",
                raw_match=m.group(0),
            )

    # 2. Explicit key=value epoch / retry-after tokens
    m = _KV_EPOCH_RE.search(raw)
    if m:
        ts = parse_reset_epoch_value(m.group(1))
        if ts is not None:
            return ResetHint(
                delay_sec=max(0.0, ts - now_epoch),
                reset_at=datetime.fromtimestamp(ts, tz=timezone.utc),
                is_absolute=True,
                source="text_epoch",
                raw_match=m.group(0),
            )

    m = _KV_RETRY_MS_RE.search(raw)
    if m:
        sec = parse_retry_after_value(m.group(1), unit_ms=True)
        if sec is not None:
            return ResetHint(
                delay_sec=sec,
                reset_at=now_utc + timedelta(seconds=sec),
                is_absolute=False,
                source="text_retry_after",
                raw_match=m.group(0),
            )

    m = _KV_RETRY_SEC_RE.search(raw)
    if m:
        sec = parse_retry_after_value(m.group(1), unit_ms=False)
        if sec is not None:
            return ResetHint(
                delay_sec=sec,
                reset_at=now_utc + timedelta(seconds=sec),
                is_absolute=False,
                source="text_retry_after",
                raw_match=m.group(0),
            )

    # 3. ISO-8601 / RFC-3339 timestamp
    m = _ISO_TS_RE.search(raw)
    if m:
        ts = parse_reset_epoch_value(m.group(1))
        if ts is not None:
            return ResetHint(
                delay_sec=max(0.0, ts - now_epoch),
                reset_at=datetime.fromtimestamp(ts, tz=timezone.utc),
                is_absolute=True,
                source="text_iso",
                raw_match=m.group(0),
            )

    # 4. Relative duration anchored to try-again / resets / wait trigger
    m = _RELATIVE_TRIGGER_RE.search(raw)
    if m:
        dur_blob = m.group(1)
        total_sec = 0.0
        parts_found = 0
        for pm in _DURATION_PART_RE.finditer(dur_blob):
            qty = float(pm.group(1))
            unit = pm.group(2).lower()
            mult = _UNIT_SECONDS.get(unit)
            if mult is not None:
                total_sec += qty * mult
                parts_found += 1
        if parts_found > 0 and math.isfinite(total_sec) and total_sec >= 0.0:
            return ResetHint(
                delay_sec=total_sec,
                reset_at=now_utc + timedelta(seconds=total_sec),
                is_absolute=False,
                source="text_relative",
                raw_match=m.group(0),
            )

    # 5. Absolute Month + Day (+ optional Year) + Time (+ optional TZ)
    m = _ABS_DATE_TIME_RE.search(raw)
    if m:
        month = _MONTH_MAP.get(m.group("month").lower())
        day = int(m.group("day"))
        clock = _parse_clock_components(
            m.group("hour"), m.group("minute"), m.group("second"), m.group("ampm")
        )
        if month is not None and 1 <= day <= 31 and clock is not None:
            tz_cap = m.group("tz_paren") or m.group("tz_bare")
            tz = _resolve_tz(tz_cap)
            now_tz = now_utc.astimezone(tz)
            year_raw = m.group("year")
            hour, minute, second = clock
            try:
                if year_raw is not None:
                    target_dt = datetime(
                        int(year_raw), month, day, hour, minute, second, tzinfo=tz
                    )
                else:
                    year = now_tz.year
                    target_dt = datetime(year, month, day, hour, minute, second, tzinfo=tz)
                    if target_dt < now_tz - timedelta(hours=12):
                        target_dt = datetime(
                            year + 1, month, day, hour, minute, second, tzinfo=tz
                        )
            except ValueError:
                target_dt = None
            if target_dt is not None:
                target_utc = target_dt.astimezone(timezone.utc)
                return ResetHint(
                    delay_sec=max(0.0, target_utc.timestamp() - now_epoch),
                    reset_at=target_utc,
                    is_absolute=True,
                    source="text_datetime",
                    raw_match=m.group(0),
                )

    # 6. Clock time only (+ optional TZ), rolling to next day if already passed
    m = _ABS_CLOCK_RE.search(raw)
    if m:
        clock = _parse_clock_components(
            m.group("hour"), m.group("minute"), m.group("second"), m.group("ampm")
        )
        if clock is not None:
            tz_cap = m.group("tz_paren") or m.group("tz_bare")
            tz = _resolve_tz(tz_cap)
            now_tz = now_utc.astimezone(tz)
            hour, minute, second = clock
            try:
                target_dt = datetime(
                    now_tz.year, now_tz.month, now_tz.day, hour, minute, second, tzinfo=tz
                )
            except ValueError:
                target_dt = None
            if target_dt is not None:
                if target_dt <= now_tz:
                    target_dt = target_dt + timedelta(days=1)
                target_utc = target_dt.astimezone(timezone.utc)
                return ResetHint(
                    delay_sec=max(0.0, target_utc.timestamp() - now_epoch),
                    reset_at=target_utc,
                    is_absolute=True,
                    source="text_clock",
                    raw_match=m.group(0),
                )

    return None


def compute_limit_wait_plan(
    *,
    error_kind: str,
    error_message: str,
    reset_at_epoch_sec: float | None = None,
    retry_after_sec: float | None = None,
    retry_index: int = 0,
    backoff_index: int | None = None,
    max_limit_retries: int = 5,
    max_limit_wait_sec: float = 21600.0,
    reset_buffer_sec: float = 5.0,
    rate_limit_fallback_wait_sec: float = 30.0,
    quota_fallback_wait_sec: float = 0.0,
    now: datetime | None = None,
) -> LimitWaitPlan:
    """Decide whether and how long to wait before retrying a limit-failed level."""
    if error_kind not in ("quota_exhausted", "rate_limited"):
        return LimitWaitPlan(should_wait=False, skip_reason="not a limit error")
    if max_limit_retries <= 0:
        return LimitWaitPlan(should_wait=False, skip_reason="limit waiting disabled")
    if retry_index >= max_limit_retries:
        return LimitWaitPlan(
            should_wait=False,
            skip_reason=f"exhausted max limit retries ({retry_index}/{max_limit_retries})",
        )

    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_epoch = now_utc.timestamp()
    buf = max(0.0, float(reset_buffer_sec))

    hint: ResetHint | None = None

    # 1. Structured absolute reset timestamp (preferred when not stale in the past)
    if reset_at_epoch_sec is not None and reset_at_epoch_sec >= now_epoch - 5.0:
        delay = max(0.0, reset_at_epoch_sec - now_epoch)
        hint = ResetHint(
            delay_sec=delay,
            reset_at=datetime.fromtimestamp(reset_at_epoch_sec, tz=timezone.utc),
            is_absolute=True,
            source="structured_reset_at",
        )

    # 2. Structured relative retry_after seconds
    if hint is None and retry_after_sec is not None and retry_after_sec >= 0.0:
        hint = ResetHint(
            delay_sec=float(retry_after_sec),
            reset_at=now_utc + timedelta(seconds=float(retry_after_sec)),
            is_absolute=False,
            source="structured_retry_after",
        )

    # 3. Text parsing from CLI error message
    if hint is None:
        hint = parse_reset_time_from_text(error_message, now=now_utc)

    # 4. Apply buffer or fallback backoff
    if hint is not None:
        extra_buf = buf if hint.is_absolute else min(buf, 1.0)
        wait_sec = max(0.05, hint.delay_sec + extra_buf)
        reset_at = now_utc + timedelta(seconds=wait_sec)
        source = hint.source
    elif error_kind == "rate_limited" and rate_limit_fallback_wait_sec > 0.0:
        eff_backoff_idx = retry_index if backoff_index is None else max(0, int(backoff_index))
        wait_sec = min(300.0, float(rate_limit_fallback_wait_sec) * (2**eff_backoff_idx))
        reset_at = now_utc + timedelta(seconds=wait_sec)
        source = "rate_limit_backoff"
    elif error_kind == "quota_exhausted" and quota_fallback_wait_sec > 0.0:
        wait_sec = float(quota_fallback_wait_sec)
        reset_at = now_utc + timedelta(seconds=wait_sec)
        source = "quota_fallback"
    else:
        return LimitWaitPlan(
            should_wait=False,
            skip_reason="no reset time found in CLI output",
        )

    if max_limit_wait_sec > 0.0 and wait_sec > max_limit_wait_sec:
        return LimitWaitPlan(
            should_wait=False,
            wait_sec=wait_sec,
            reset_at=reset_at,
            source=source,
            skip_reason=(
                f"reset wait {format_wait_duration(wait_sec)} exceeds "
                f"--max-limit-wait-sec {int(max_limit_wait_sec)}"
            ),
        )

    return LimitWaitPlan(
        should_wait=True,
        wait_sec=wait_sec,
        reset_at=reset_at,
        source=source,
    )
