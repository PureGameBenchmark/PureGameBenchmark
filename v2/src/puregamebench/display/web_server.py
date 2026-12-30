"""Local single-port HTTP + WebSocket live server for ``--display web``."""
from __future__ import annotations

from collections import deque
from importlib.resources.abc import Traversable
import json
import mimetypes
from pathlib import Path
import threading
import time
from typing import Any
import urllib.parse

from puregamebench.core.events import DEFAULT_COALESCE_TYPES, Event, EventBus, Subscription
from puregamebench.display._state import LiveStateTracker

_INSTALL_HINT = (
    'Web display requires optional dependencies. Install with: pip install "puregamebench[web]"'
)

_EXTRA_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".woff2": "font/woff2",
    ".wasm": "application/wasm",
}

_FALLBACK_LIVE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>PureGameBenchmark Live</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; padding: 2rem; }
    code { background: #1e293b; padding: 0.2rem 0.4rem; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>PureGameBenchmark Live Server</h1>
  <p>WebSocket stream active on <code>/ws</code> (built frontend bundle not found).</p>
</body>
</html>
"""


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def ensure_websockets_available() -> Any:
    """Import ``websockets`` lazily or raise an informative ImportError."""
    try:
        import websockets
        import websockets.datastructures  # noqa: F401
        import websockets.exceptions  # noqa: F401
        import websockets.http11  # noqa: F401
        import websockets.sync.server  # noqa: F401
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return websockets


def _guess_content_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in _EXTRA_MIME_TYPES:
        return _EXTRA_MIME_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _safe_rel_parts(raw_path: str) -> tuple[str, ...] | None:
    """Validate URL path and split into safe relative path segments, or None if unsafe."""
    path_only = urllib.parse.unquote(raw_path.split("?", 1)[0])
    if "\\" in path_only or "\x00" in path_only:
        return None
    stripped = path_only.lstrip("/")
    if not stripped:
        return ("index.html",)
    parts = [p for p in stripped.split("/") if p]
    if any(p in (".", "..") for p in parts):
        return None
    return tuple(parts)


def _lookup_static_file(
    root: Path | Traversable | None, parts: tuple[str, ...]
) -> bytes | None:
    if root is None:
        return None
    try:
        node: Path | Traversable = root
        for part in parts:
            node = node.joinpath(part)
        if node.is_file():
            return node.read_bytes()
    except (OSError, ValueError):
        return None
    return None


class _ClientBroadcastQueue:
    """Bounded per-WebSocket-client send queue with coalescing for stream deltas."""

    def __init__(self, maxsize: int = 256) -> None:
        self._maxsize = maxsize
        self._cond = threading.Condition()
        self._queue: deque[tuple[str, str]] = deque()
        self._closed = False

    def push(self, event_type: str, encoded: str) -> None:
        with self._cond:
            if self._closed:
                return
            is_coalescable = event_type in DEFAULT_COALESCE_TYPES
            if len(self._queue) >= self._maxsize:
                if is_coalescable:
                    # Drop oldest coalescable message or discard newest delta
                    for idx, (etype, _) in enumerate(self._queue):
                        if etype in DEFAULT_COALESCE_TYPES:
                            del self._queue[idx]
                            self._queue.append((event_type, encoded))
                            break
                    self._cond.notify_all()
                    return
                # Critical event: evict one coalescable frame if present
                for idx, (etype, _) in enumerate(self._queue):
                    if etype in DEFAULT_COALESCE_TYPES:
                        del self._queue[idx]
                        break
            self._queue.append((event_type, encoded))
            self._cond.notify_all()

    def pop(self, timeout: float = 0.2) -> tuple[str, str] | None:
        with self._cond:
            if not self._queue and not self._closed:
                self._cond.wait(timeout=timeout)
            if self._queue:
                return self._queue.popleft()
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class WebLiveServer:
    """Single-port HTTP static + WebSocket live server bound to localhost."""

    def __init__(
        self,
        event_bus: EventBus,
        *,
        web_dist_dir: Path | Traversable | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._event_bus = event_bus
        self._web_dist_dir = web_dist_dir
        self._host = host
        self._requested_port = port
        self._bound_port = port

        self._tracker = LiveStateTracker()
        self._clients_lock = threading.Lock()
        self._clients: set[_ClientBroadcastQueue] = set()
        self._stop_event = threading.Event()

        self._sub: Subscription | None = None
        self._event_thread: threading.Thread | None = None
        self._server: Any = None
        self._server_thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self._bound_port}"

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._bound_port}/#/live"

    @property
    def ws_url(self) -> str:
        return f"ws://{self._host}:{self._bound_port}/ws"

    def get_state_sync(self) -> dict[str, Any]:
        """Return a thread-safe deep copy of the cached live state_sync payload."""
        return self._tracker.to_state_sync_payload()

    def wait_for_batch_finished(self, timeout: float = 2.0) -> bool:
        """Wait until ``batch_finished`` has been ingested by the server."""
        return self._tracker.finished_event.wait(timeout=timeout)

    def _build_state_sync_wire_locked(self) -> str:
        envelope = {
            "type": "state_sync",
            "seq": self._tracker.last_seq,
            "ts_ms": _now_ms(),
            "payload": self._tracker.to_state_sync_payload(),
        }
        return json.dumps(envelope, ensure_ascii=False)

    def _broadcast_event(self, event: Event) -> None:
        wire = json.dumps(
            {
                "type": event.type,
                "seq": event.seq,
                "ts_ms": event.ts_ms,
                "payload": event.payload,
            },
            ensure_ascii=False,
        )
        with self._clients_lock:
            clients = list(self._clients)
        for q in clients:
            q.push(event.type, wire)

    def _consume_events(self) -> None:
        assert self._sub is not None
        for event in self._sub:
            self._tracker.apply(event.type, event.payload, seq=event.seq)
            self._broadcast_event(event)

    def _process_http_request(self, connection: Any, request: Any) -> Any:
        from websockets.datastructures import Headers
        from websockets.http11 import Response

        raw_path = str(getattr(request, "path", "/") or "/")
        path_only = urllib.parse.unquote(raw_path.split("?", 1)[0])

        if path_only == "/ws":
            origin = str(request.headers.get("Origin", "") or "").strip()
            if origin:
                parsed_origin = urllib.parse.urlparse(origin)
                allowed_hosts = {"127.0.0.1", "localhost", "::1", self._host}
                origin_port = parsed_origin.port or (
                    443 if parsed_origin.scheme == "https" else 80 if parsed_origin.scheme == "http" else None
                )
                if (
                    parsed_origin.scheme not in ("http", "https")
                    or (parsed_origin.hostname or "").lower() not in allowed_hosts
                    or (self._bound_port and origin_port != self._bound_port)
                ):
                    body = b"Forbidden Origin\n"
                    return Response(
                        403,
                        "Forbidden",
                        Headers(
                            [
                                ("Content-Type", "text/plain; charset=utf-8"),
                                ("Content-Length", str(len(body))),
                                ("Connection", "close"),
                            ]
                        ),
                        body,
                    )
            upgrade = str(request.headers.get("Upgrade", "")).lower()
            if upgrade == "websocket":
                return None
            body = b"WebSocket upgrade required on /ws\n"
            return Response(
                426,
                "Upgrade Required",
                Headers(
                    [
                        ("Content-Type", "text/plain; charset=utf-8"),
                        ("Content-Length", str(len(body))),
                        ("Connection", "close"),
                    ]
                ),
                body,
            )

        method = str(getattr(request, "method", "GET") or "GET").upper()
        if method not in ("GET", "HEAD"):
            body = b"Method Not Allowed\n"
            return Response(
                405,
                "Method Not Allowed",
                Headers(
                    [
                        ("Content-Type", "text/plain; charset=utf-8"),
                        ("Content-Length", str(len(body))),
                        ("Connection", "close"),
                    ]
                ),
                b"" if method == "HEAD" else body,
            )

        parts = _safe_rel_parts(raw_path)
        if parts is None:
            body = b"Forbidden\n"
            return Response(
                403,
                "Forbidden",
                Headers(
                    [
                        ("Content-Type", "text/plain; charset=utf-8"),
                        ("Content-Length", str(len(body))),
                        ("Connection", "close"),
                    ]
                ),
                b"" if method == "HEAD" else body,
            )

        data = _lookup_static_file(self._web_dist_dir, parts)
        served_name = parts[-1]

        # SPA fallback or pre-Task-12 live placeholder for root/index
        if data is None and parts == ("index.html",):
            data = _FALLBACK_LIVE_HTML.encode("utf-8")
            served_name = "index.html"
        elif (
            data is None
            and parts[0] not in ("assets", "data")
            and "." not in parts[-1]
        ):
            index_bytes = _lookup_static_file(self._web_dist_dir, ("index.html",))
            if index_bytes is not None:
                data = index_bytes
                served_name = "index.html"

        if data is None:
            body = b"Not Found\n"
            return Response(
                404,
                "Not Found",
                Headers(
                    [
                        ("Content-Type", "text/plain; charset=utf-8"),
                        ("Content-Length", str(len(body))),
                        ("Connection", "close"),
                    ]
                ),
                b"" if method == "HEAD" else body,
            )

        ctype = _guess_content_type(served_name)
        headers = Headers(
            [
                ("Content-Type", ctype),
                ("Content-Length", str(len(data))),
                ("Cache-Control", "no-cache" if served_name == "index.html" else "public, max-age=300"),
                ("Connection", "close"),
            ]
        )
        return Response(200, "OK", headers, b"" if method == "HEAD" else data)

    def _ws_handler(self, conn: Any) -> None:
        from websockets.exceptions import ConnectionClosed

        client_q = _ClientBroadcastQueue(maxsize=256)
        with self._tracker.lock:
            initial_sync = self._build_state_sync_wire_locked()
            with self._clients_lock:
                client_q.push("state_sync", initial_sync)
                self._clients.add(client_q)

        try:
            while not self._stop_event.is_set():
                # Drain any queued outbound frames first
                msg = client_q.pop(timeout=0.1)
                if msg is not None:
                    _, encoded = msg
                    conn.send(encoded)
                    # Drain burst without waiting
                    while not self._stop_event.is_set():
                        nxt = client_q.pop(timeout=0.0)
                        if nxt is None:
                            break
                        conn.send(nxt[1])

                # Non-blocking read to detect disconnects or handle request_sync
                try:
                    incoming = conn.recv(timeout=0)
                except TimeoutError:
                    continue
                except ConnectionClosed:
                    break

                if isinstance(incoming, str):
                    try:
                        parsed = json.loads(incoming)
                    except json.JSONDecodeError:
                        parsed = None
                    if isinstance(parsed, dict) and parsed.get("type") == "request_sync":
                        with self._tracker.lock:
                            sync_wire = self._build_state_sync_wire_locked()
                        conn.send(sync_wire)
        except ConnectionClosed:
            pass
        finally:
            client_q.close()
            with self._clients_lock:
                self._clients.discard(client_q)

    def start(self) -> WebLiveServer:
        """Start the EventBus consumer and local HTTP+WebSocket server."""
        ensure_websockets_available()
        from websockets.sync.server import serve

        if self._server is not None:
            return self

        self._stop_event.clear()
        try:
            self._server = serve(
                self._ws_handler,
                self._host,
                self._requested_port,
                process_request=self._process_http_request,
                close_timeout=0.5,
            )
            sockname = self._server.socket.getsockname()
            self._bound_port = int(sockname[1])

            self._sub = self._event_bus.subscribe(maxsize=256)
            self._event_thread = threading.Thread(
                target=self._consume_events,
                name="pgb-web-events",
                daemon=True,
            )
            self._event_thread.start()

            self._server_thread = threading.Thread(
                target=self._server.serve_forever,
                name="pgb-web-server",
                daemon=True,
            )
            self._server_thread.start()
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self, timeout: float = 5.0) -> None:
        """Drain pending events, close connected clients, and shut down the server."""
        if self._sub is not None:
            self._sub.close()
        if self._event_thread is not None and self._event_thread.is_alive():
            self._event_thread.join(timeout=min(timeout, 2.0))

        self._stop_event.set()
        with self._clients_lock:
            clients = list(self._clients)
        for q in clients:
            q.close()

        if self._server is not None:
            if self._server_thread is not None and self._server_thread.is_alive():
                try:
                    self._server.shutdown()
                except OSError:
                    pass
            else:
                try:
                    self._server.socket.close()
                except OSError:
                    pass
        if self._server_thread is not None and self._server_thread.is_alive():
            self._server_thread.join(timeout=timeout)

        self._sub = None
        self._event_thread = None
        self._server = None
        self._server_thread = None

    def __enter__(self) -> WebLiveServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()
