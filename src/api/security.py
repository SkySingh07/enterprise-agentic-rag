"""API authentication, sliding-window rate limiting, and concurrency admission."""

from __future__ import annotations

import hashlib
import hmac
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException, Request

from config.settings import Settings


@dataclass(frozen=True)
class RateLimitResult:
    """Decision returned by SlidingWindowRateLimiter.check_and_record()."""

    allowed: bool
    retry_after_seconds: int = 0
    scope: str | None = None


def _extract_presented_api_key(request: Request) -> str | None:
    """Extract API key from X-API-Key or Authorization: Bearer without logging."""
    x_key = request.headers.get("X-API-Key") or request.headers.get("x-api-key")
    if isinstance(x_key, str) and x_key.strip():
        return x_key.strip()
    auth_header = request.headers.get("Authorization") or request.headers.get(
        "authorization"
    )
    if isinstance(auth_header, str):
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    return None


def verify_api_credentials(request: Request, settings: Settings) -> str:
    """Validate API credentials in constant time and return a safe client ID.

    Never stores or returns the raw API key; returns a truncated SHA-256 digest
    when authenticated or ``"unauthenticated_local"`` when auth is disabled.
    """
    if not settings.api_auth_enabled:
        return "unauthenticated_local"

    expected_secret = settings.api_auth_key
    expected_val = (
        expected_secret.get_secret_value().strip()
        if expected_secret is not None
        else ""
    )
    if not expected_val:
        raise HTTPException(
            status_code=503,
            detail="API authentication is enabled but misconfigured.",
        )

    presented = _extract_presented_api_key(request)
    if not presented or not hmac.compare_digest(
        presented.encode("utf-8"),
        expected_val.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    digest = hashlib.sha256(presented.encode("utf-8")).hexdigest()[:12]
    return f"client:{digest}"


class SlidingWindowRateLimiter:
    """Thread-safe, bounded-memory sliding-window rate limiter using monotonic time."""

    def __init__(
        self,
        *,
        global_rpm: int,
        client_rpm: int,
        window_seconds: float = 60.0,
        max_clients: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if global_rpm < 1 or client_rpm < 1:
            raise ValueError("global_rpm and client_rpm must be >= 1")
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be positive")
        if max_clients < 1:
            raise ValueError("max_clients must be >= 1")
        self._global_rpm = global_rpm
        self._client_rpm = client_rpm
        self._window = window_seconds
        self._max_clients = max_clients
        self._clock = clock
        self._lock = threading.Lock()
        self._global_hits: deque[float] = deque()
        self._client_hits: OrderedDict[str, deque[float]] = OrderedDict()

    def _prune_deque(self, dq: deque[float], cutoff: float) -> None:
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def _prune_expired_clients(self, cutoff: float) -> None:
        empty_keys: list[str] = []
        for cid, dq in self._client_hits.items():
            self._prune_deque(dq, cutoff)
            if not dq:
                empty_keys.append(cid)
        for cid in empty_keys:
            self._client_hits.pop(cid, None)

    def check_and_record(self, client_id: str) -> RateLimitResult:
        """Check global and per-client limits; record hit only if both allow."""
        now = self._clock()
        cutoff = now - self._window
        with self._lock:
            self._prune_deque(self._global_hits, cutoff)
            client_dq = self._client_hits.get(client_id)
            if client_dq is not None:
                self._prune_deque(client_dq, cutoff)
                if not client_dq:
                    self._client_hits.pop(client_id, None)
                    client_dq = None

            if len(self._global_hits) >= self._global_rpm:
                wait_s = max(1, math.ceil((self._global_hits[0] + self._window) - now))
                return RateLimitResult(
                    allowed=False,
                    retry_after_seconds=wait_s,
                    scope="global",
                )

            if client_dq is not None and len(client_dq) >= self._client_rpm:
                wait_s = max(1, math.ceil((client_dq[0] + self._window) - now))
                self._client_hits.move_to_end(client_id)
                return RateLimitResult(
                    allowed=False,
                    retry_after_seconds=wait_s,
                    scope="client",
                )

            if client_dq is None:
                if len(self._client_hits) >= self._max_clients:
                    self._prune_expired_clients(cutoff)
                while len(self._client_hits) >= self._max_clients:
                    self._client_hits.popitem(last=False)
                client_dq = deque()
                self._client_hits[client_id] = client_dq
            else:
                self._client_hits.move_to_end(client_id)

            self._global_hits.append(now)
            client_dq.append(now)
            return RateLimitResult(allowed=True)


class ConcurrencyAdmissionGate:
    """Non-blocking concurrency gate preventing unbounded thread/queue growth."""

    def __init__(self, max_concurrent: int) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self._max_concurrent = max_concurrent
        self._sem = threading.BoundedSemaphore(max_concurrent)

    def try_acquire(self) -> bool:
        """Acquire a slot immediately without waiting; return False if full."""
        return self._sem.acquire(blocking=False)

    def release(self) -> None:
        """Release a previously acquired slot."""
        self._sem.release()
