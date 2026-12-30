"""Thread-safe bounded EventBus with per-subscriber backpressure isolation."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import threading
import time
from typing import Any

DEFAULT_COALESCE_TYPES: frozenset[str] = frozenset({"token_delta", "token_counts"})


@dataclass
class Event:
    """Single event emitted through EventBus."""

    type: str
    seq: int
    ts_ms: int
    payload: dict[str, Any]


class Subscription:
    """Bounded per-consumer subscription queue with coalescing and critical overflow."""

    def __init__(
        self,
        bus: EventBus,
        maxsize: int = 256,
        coalesce_types: Iterable[str] = DEFAULT_COALESCE_TYPES,
    ) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self._bus = bus
        self._maxsize = maxsize
        self._coalesce_types = frozenset(coalesce_types)
        self._cond = threading.Condition()
        self._queue: deque[Event] = deque()
        self._overflow: deque[Event] = deque()
        self._closed = False
        self._dropped_count = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def coalesce_types(self) -> frozenset[str]:
        return self._coalesce_types

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def dropped_count(self) -> int:
        with self._cond:
            return self._dropped_count

    def qsize(self) -> int:
        with self._cond:
            return len(self._queue) + len(self._overflow)

    def _evict_coalescable_locked(
        self, event_type: str | None = None, slot: Any = None
    ) -> bool:
        """Evict one coalescable entry from _queue, preferring matching (type, slot)."""
        if event_type is not None:
            for idx, existing in enumerate(self._queue):
                if (
                    existing.type == event_type
                    and existing.payload.get("slot") == slot
                ):
                    del self._queue[idx]
                    self._dropped_count += 1
                    return True
        for idx, existing in enumerate(self._queue):
            if existing.type in self._coalesce_types:
                del self._queue[idx]
                self._dropped_count += 1
                return True
        return False

    def _enqueue(self, event: Event) -> None:
        with self._cond:
            if self._closed:
                return
            is_coalescable = event.type in self._coalesce_types
            if self._overflow:
                if is_coalescable:
                    self._dropped_count += 1
                else:
                    self._overflow.append(event)
                self._cond.notify_all()
                return

            if len(self._queue) < self._maxsize:
                self._queue.append(event)
            elif is_coalescable:
                if self._evict_coalescable_locked(
                    event.type, event.payload.get("slot")
                ):
                    self._queue.append(event)
                else:
                    self._dropped_count += 1
            else:
                # Critical event: evict stale coalescable preview first, else overflow.
                if self._evict_coalescable_locked():
                    self._queue.append(event)
                else:
                    self._overflow.append(event)
            self._cond.notify_all()

    def _pop_locked(self) -> Event | None:
        if self._queue:
            item = self._queue.popleft()
            if self._overflow and len(self._queue) < self._maxsize:
                self._queue.append(self._overflow.popleft())
            return item
        if self._overflow:
            return self._overflow.popleft()
        return None

    def _mark_closed(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def get(self, timeout: float | None = None) -> Event | None:
        """Return next queued Event, or None on timeout or after close+drain."""
        with self._cond:
            if timeout is None:
                while not self._queue and not self._overflow and not self._closed:
                    self._cond.wait()
            elif timeout > 0:
                deadline = time.monotonic() + timeout
                while not self._queue and not self._overflow and not self._closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
            return self._pop_locked()

    def get_nowait(self) -> Event | None:
        """Return next queued Event without blocking, or None if empty."""
        with self._cond:
            return self._pop_locked()

    def drain(self) -> list[Event]:
        """Pop and return all currently buffered Events in FIFO order."""
        with self._cond:
            items = list(self._queue) + list(self._overflow)
            self._queue.clear()
            self._overflow.clear()
            return items

    def close(self) -> None:
        """Unsubscribe from the bus and mark this subscription closed."""
        self._bus.unsubscribe(self)
        self._mark_closed()

    def __iter__(self) -> Iterator[Event]:
        while (event := self.get()) is not None:
            yield event


class EventBus:
    """Thread-safe publish/subscribe bus with monotonic seq and timestamps."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._subscribers: list[Subscription] = []
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def subscribe(
        self,
        maxsize: int = 256,
        coalesce_types: frozenset[str] = DEFAULT_COALESCE_TYPES,
    ) -> Subscription:
        """Create and register a bounded Subscription."""
        sub = Subscription(self, maxsize=maxsize, coalesce_types=coalesce_types)
        with self._lock:
            if self._closed:
                sub._mark_closed()
            else:
                self._subscribers.append(sub)
        return sub

    def unsubscribe(self, subscription: Subscription) -> None:
        """Remove a Subscription from future event deliveries."""
        with self._lock:
            try:
                self._subscribers.remove(subscription)
            except ValueError:
                pass

    def publish(
        self, event_type: str, payload: dict[str, Any] | None = None
    ) -> None:
        """Publish an Event to all subscribers without blocking."""
        data = dict(payload) if payload is not None else {}
        with self._lock:
            if self._closed:
                return
            self._seq += 1
            event = Event(
                type=event_type,
                seq=self._seq,
                ts_ms=time.time_ns() // 1_000_000,
                payload=data,
            )
            for sub in self._subscribers:
                sub._enqueue(event)

    def close(self) -> None:
        """Close the bus and notify all active subscribers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            subs = list(self._subscribers)
            self._subscribers.clear()
        for sub in subs:
            sub._mark_closed()

    def __enter__(self) -> EventBus:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
