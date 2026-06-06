"""Tests for trlc_dk1_control.latency.

Runs without pytest:  python tests/test_latency.py
(also works under pytest if available).

No hardware and no Rerun viewer are required: the drain's Rerun emit is
exercised through a fake injected in place of the real ``send_columns`` call.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trlc_dk1_control.latency import Channel, LatencyTracker


def test_record_is_noop_when_disabled():
    tr = LatencyTracker()
    ch = tr.channel("ttyACM1/motor/loop_ms")
    assert tr.enabled is False
    for _ in range(100):
        ch.record(4.0)
    ts, vs = ch._drain()
    assert ts == [] and vs == [], "disabled tracker must not buffer samples"


def test_record_buffers_when_enabled():
    tr = LatencyTracker()
    tr._enabled = True  # bypass rerun/drain-thread; exercise buffering only
    ch = tr.channel("ttyACM1/motor/loop_ms")
    ch.record(4.0, t=1.0)
    ch.record(3.9, t=2.0)
    ts, vs = ch._drain()
    assert ts == [1.0, 2.0]
    assert vs == [4.0, 3.9]


def test_drain_empties_buffer():
    tr = LatencyTracker()
    tr._enabled = True
    ch = tr.channel("c")
    ch.record(1.0, t=0.0)
    ch._drain()
    ts, vs = ch._drain()
    assert ts == [] and vs == [], "second drain must be empty"


def test_drain_preserves_order():
    tr = LatencyTracker()
    tr._enabled = True
    ch = tr.channel("c")
    for i in range(50):
        ch.record(float(i), t=float(i))
    ts, vs = ch._drain()
    assert ts == [float(i) for i in range(50)]
    assert vs == [float(i) for i in range(50)]


def test_bounded_eviction():
    tr = LatencyTracker(maxlen=8)
    tr._enabled = True
    ch = tr.channel("c")
    for i in range(20):
        ch.record(float(i), t=float(i))
    ts, vs = ch._drain()
    assert len(vs) == 8, "deque(maxlen=8) must drop oldest"
    assert vs == [float(i) for i in range(12, 20)], "newest samples kept"


def test_channel_namespacing_and_caching():
    tr = LatencyTracker()
    a = tr.channel("ttyACM1/motor/loop_ms")
    b = tr.channel("ttyACM1/motor/loop_ms")
    c = tr.channel("ttyACM0/motor/loop_ms")  # different arm/port
    assert a is b, "same name returns same Channel (cached)"
    assert a is not c, "different port namespaces are distinct channels"
    assert a.path == "latency/ttyACM1/motor/loop_ms"
    assert c.path == "latency/ttyACM0/motor/loop_ms"


def test_timer_records_elapsed_ms():
    tr = LatencyTracker()
    tr._enabled = True
    ch = tr.channel("c")
    with ch.timer():
        time.sleep(0.01)
    ts, vs = ch._drain()
    assert len(vs) == 1
    assert 8.0 < vs[0] < 60.0, f"timer should record ~10ms, got {vs[0]:.2f}ms"


def test_timer_records_even_on_exception():
    tr = LatencyTracker()
    tr._enabled = True
    ch = tr.channel("c")
    try:
        with ch.timer():
            raise ValueError("boom")
    except ValueError:
        pass
    ts, vs = ch._drain()
    assert len(vs) == 1, "timer must record duration even when block raises"


def test_drain_once_emits_with_capture_timestamps():
    tr = LatencyTracker()
    tr._enabled = True
    calls = []
    tr._emit = lambda path, ts, vs: calls.append((path, list(ts), list(vs)))

    ch1 = tr.channel("ttyACM1/motor/loop_ms")
    ch2 = tr.channel("ttyACM1/server/loop_ms")
    ch1.record(4.0, t=10.0)
    ch1.record(4.1, t=10.1)
    ch2.record(3.3, t=10.0)

    tr._drain_once()

    by_path = {c[0]: c for c in calls}
    assert by_path["latency/ttyACM1/motor/loop_ms"][1] == [10.0, 10.1]
    assert by_path["latency/ttyACM1/motor/loop_ms"][2] == [4.0, 4.1]
    assert by_path["latency/ttyACM1/server/loop_ms"][2] == [3.3]


def test_drain_once_skips_empty_channels():
    tr = LatencyTracker()
    tr._enabled = True
    calls = []
    tr._emit = lambda path, ts, vs: calls.append(path)
    tr.channel("empty")  # never recorded to
    tr._drain_once()
    assert calls == [], "empty channels must not emit"


def test_enable_disable_lifecycle_without_viewer():
    # Inject a fake rerun so enable() neither imports the real SDK nor spawns a viewer.
    tr = LatencyTracker(drain_hz=200.0)
    emitted = []
    tr._emit = lambda path, ts, vs: emitted.append((path, list(vs)))
    tr._bind_recording = lambda spawn, save_path: None  # skip rerun init

    ch = tr.channel("c")
    tr.enable()
    assert tr.enabled is True
    ch.record(1.0, t=0.0)
    ch.record(2.0, t=1.0)
    time.sleep(0.1)  # let the drain thread flush
    tr.disable()
    assert tr.enabled is False
    flat = [v for _, vs in emitted for v in vs]
    assert 1.0 in flat and 2.0 in flat, f"drain thread should have emitted samples, got {emitted}"


def test_enable_is_idempotent():
    tr = LatencyTracker()
    tr._bind_recording = lambda spawn, save_path: None
    tr.enable()
    t1 = tr._drain_thread
    tr.enable()  # second call must not start a second thread
    assert tr._drain_thread is t1
    tr.disable()


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            import traceback
            print(f"FAIL {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(fns) - failures}/{len(fns)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run())
