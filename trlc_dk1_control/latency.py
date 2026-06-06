"""Live latency / jitter / freshness instrumentation, streamed to Rerun.

Design (see docs/superpowers/specs/2026-06-06-latency-instrumentation-design.md):

  * A process-global ``LatencyTracker``, **disabled by default**.  Components grab
    a ``Channel`` once and call ``channel.record(value)`` on their hot path.
  * When the tracker is disabled, ``record`` is a single boolean check + return —
    safe to call from the 250 Hz motor loop.  When enabled it appends
    ``(monotonic_ts, value)`` to a bounded ``deque`` (single-producer).
  * A background **drain thread** (~15 Hz) consumes each deque via ``popleft``
    (never iterates it — that would race the producer) and emits **one** batched
    ``rr.send_columns`` per channel, carrying the *original capture timestamps*.
    No percentiles are computed live: raw scalars go to Rerun, the viewer
    aggregates, and offline ``profile_latency.py`` keeps the percentile math.

Channels are namespaced by the caller, normally by serial port, e.g.
``"ttyACM1/motor/loop_ms"`` → Rerun entity ``latency/ttyACM1/motor/loop_ms``.
This keeps the bimanual case (two arms) from colliding into one series.

Enable via any of:
  * ``latency.enable()``
  * env var ``DK1_LATENCY=1`` (``latency.maybe_enable_from_env()``)
  * a LeRobot config field (``--robot.latency=true``) that calls ``enable()``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque

logger = logging.getLogger(__name__)

_DEFAULT_MAXLEN = 8192
_DEFAULT_DRAIN_HZ = 15.0
_TIMELINE = "monotonic"


class Channel:
    """One named time-series.  Single-producer buffer drained by the tracker."""

    __slots__ = ("path", "_buf", "_tracker")

    def __init__(self, path: str, tracker: "LatencyTracker", maxlen: int) -> None:
        self.path = path
        self._buf: deque[tuple[float, float]] = deque(maxlen=maxlen)
        self._tracker = tracker

    def record(self, value: float, t: float | None = None) -> None:
        """Append a sample.  No-op (and allocation-free) when tracking is off."""
        if not self._tracker._enabled:
            return
        self._buf.append((time.monotonic() if t is None else t, value))

    def timer(self) -> "_Timer":
        """Context manager that records the wrapped block's duration in ms.

        Use for cold paths.  Inside the 250/300 Hz loops, prefer an explicit
        ``perf_counter`` diff + ``record`` (the ``with`` machinery is ~3x the cost).
        """
        return _Timer(self)

    def _drain(self) -> tuple[list[float], list[float]]:
        """Consume all buffered samples via ``popleft`` (SPSC-safe, no iteration)."""
        buf = self._buf
        ts: list[float] = []
        vs: list[float] = []
        while True:
            try:
                t, v = buf.popleft()
            except IndexError:
                break
            ts.append(t)
            vs.append(v)
        return ts, vs


class _Timer:
    __slots__ = ("_ch", "_t0")

    def __init__(self, ch: Channel) -> None:
        self._ch = ch

    def __enter__(self) -> "_Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> bool:
        self._ch.record((time.perf_counter() - self._t0) * 1e3)
        return False


class LatencyTracker:
    def __init__(
        self, maxlen: int = _DEFAULT_MAXLEN, drain_hz: float = _DEFAULT_DRAIN_HZ
    ) -> None:
        self._enabled = False
        self._channels: dict[str, Channel] = {}
        self._reg_lock = threading.Lock()  # guards channel registration only
        self._maxlen = maxlen
        self._drain_hz = drain_hz
        self._drain_thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def channel(self, name: str) -> Channel:
        """Get-or-create a channel.  Call once at setup and reuse the handle."""
        ch = self._channels.get(name)
        if ch is not None:
            return ch
        with self._reg_lock:
            ch = self._channels.get(name)
            if ch is None:
                ch = Channel(f"latency/{name}", self, self._maxlen)
                # Copy-on-write so the drain thread can read _channels lock-free.
                new = dict(self._channels)
                new[name] = ch
                self._channels = new
        return ch

    # -- lifecycle ---------------------------------------------------------

    def enable(self, *, spawn: bool = True, save_path: str | None = None) -> None:
        if self._enabled:
            return
        self._bind_recording(spawn, save_path)
        self._enabled = True
        self._drain_thread = threading.Thread(
            target=self._drain_loop, daemon=True, name="dk1-latency-drain"
        )
        self._drain_thread.start()
        logger.info("LatencyTracker enabled (drain %.0f Hz)", self._drain_hz)

    def disable(self) -> None:
        if not self._enabled:
            return
        self._enabled = False
        if self._drain_thread is not None:
            self._drain_thread.join(timeout=2.0)
            self._drain_thread = None
        logger.info("LatencyTracker disabled")

    # -- rerun binding (overridable in tests) ------------------------------

    def _bind_recording(self, spawn: bool, save_path: str | None) -> None:
        """Reuse an active Rerun recording if one exists, else start our own."""
        import rerun as rr

        if rr.get_global_data_recording() is None:
            rr.init("dk1_latency", spawn=spawn)
            if save_path:
                rr.save(save_path)
        elif save_path:
            logger.warning(
                "save_path ignored: logging into an existing Rerun recording"
            )

    def _emit(self, path: str, ts: list[float], vs: list[float]) -> None:
        import numpy as np
        import rerun as rr

        rr.send_columns(
            path,
            indexes=[rr.TimeColumn(_TIMELINE, duration=np.asarray(ts, dtype=np.float64))],
            columns=rr.Scalars.columns(scalars=np.asarray(vs, dtype=np.float64)),
        )

    # -- drain -------------------------------------------------------------

    def _drain_once(self) -> None:
        for ch in self._channels.values():
            ts, vs = ch._drain()
            if ts:
                self._emit(ch.path, ts, vs)

    def _drain_loop(self) -> None:
        period = 1.0 / self._drain_hz
        while self._enabled:
            time.sleep(period)
            try:
                self._drain_once()
            except Exception:  # noqa: BLE001 — drain must never kill the run
                logger.exception("latency drain error")
        try:
            self._drain_once()  # final flush
        except Exception:  # noqa: BLE001
            pass


# -- module-global facade -----------------------------------------------------

_tracker = LatencyTracker()


def get_tracker() -> LatencyTracker:
    return _tracker


def channel(name: str) -> Channel:
    return _tracker.channel(name)


def enable(*, spawn: bool = True, save_path: str | None = None) -> None:
    _tracker.enable(spawn=spawn, save_path=save_path)


def disable() -> None:
    _tracker.disable()


def enabled() -> bool:
    return _tracker._enabled


def maybe_enable_from_env() -> None:
    """Enable tracking if ``DK1_LATENCY`` is set to a truthy value."""
    val = os.environ.get("DK1_LATENCY", "")
    if val and val.lower() not in ("0", "false", "no", "off"):
        enable()
