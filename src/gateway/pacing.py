"""Process-local sequential RPM pacer for evaluation physical transport."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from src.gateway.models import GatewayTimeoutError


class RequestPacer:
    """Thread-safe sequential RPM pacer shared across evaluation stages.

    Note:
        This pacer is strictly process-local and does not coordinate requests
        across separate processes or external applications sharing a project.
    """

    def __init__(
        self,
        requests_per_minute: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute < 0.0:
            raise ValueError("requests_per_minute must be >= 0")
        self._rpm = float(requests_per_minute)
        self._min_interval = (60.0 / self._rpm) if self._rpm > 0.0 else 0.0
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._last_attempt_at: float | None = None

    @property
    def requests_per_minute(self) -> float:
        return self._rpm

    @property
    def min_interval_seconds(self) -> float:
        return self._min_interval

    def wait_for_slot(self, *, deadline: float | None = None) -> float:
        """Pace the next attempted provider submission; return waited milliseconds."""
        waited_ms = 0.0
        with self._lock:
            now = self._clock()
            if deadline is not None and now > deadline:
                raise GatewayTimeoutError(
                    "Evaluation deadline exceeded before pacing",
                    failure_stage="deadline",
                )
            if self._min_interval > 0.0 and self._last_attempt_at is not None:
                elapsed = now - self._last_attempt_at
                wait = max(0.0, self._min_interval - elapsed)
                if wait > 0.0:
                    if deadline is not None and (now + wait) > deadline:
                        raise GatewayTimeoutError(
                            "Evaluation pacing wait would exceed deadline",
                            failure_stage="deadline",
                        )
                    t_before = now
                    self._sleep(wait)
                    now = self._clock()
                    waited_ms = round(max(0.0, now - t_before) * 1000.0, 2)
                    if deadline is not None and now > deadline:
                        raise GatewayTimeoutError(
                            "Evaluation deadline exceeded after pacing",
                            failure_stage="deadline",
                        )
            self._last_attempt_at = now
        return waited_ms
