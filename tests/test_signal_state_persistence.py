import json
import os

from trading.signal_state import SignalState


def test_signal_state_atomic_save_and_reload(tmp_path):
    path = tmp_path / "signal_state.json"
    state = SignalState(str(path))
    state.record_signal("BTC/USDT:USDT", "long", 100.0, 0.8, "SentinelV9(BTC)")
    state.open_paper_position(
        "BTC/USDT:USDT", "long", 100.0, 95.0,
        strategy="SentinelV9(BTC)", tp=110.0, tp1=105.0,
    )

    loaded = SignalState(str(path))
    assert len(loaded._fired) == 1
    saved = loaded._paper_positions["BTC/USDT:USDT||SentinelV9(BTC)"]
    assert saved["entry"] == 100.0
    assert saved["sl"] == 95.0
    assert saved["tp"] == 110.0
    assert saved["tp1"] == 105.0


def test_signal_state_recovers_from_backup_when_primary_is_corrupt(tmp_path):
    path = tmp_path / "signal_state.json"
    state = SignalState(str(path))
    state.record_signal("BTC/USDT:USDT", "long", 100.0, 0.8, "SentinelV9(BTC)")
    state.record_signal("ETH/USDT:USDT", "short", 200.0, 0.7, "SentinelV9(ETH)")
    assert os.path.exists(str(path) + ".bak")

    path.write_text("{corrupt", encoding="utf-8")
    loaded = SignalState(str(path))
    assert len(loaded._fired) == 1
    assert loaded._fired[0]["symbol"] == "BTC/USDT:USDT"



def test_retention_removes_only_expired_history_and_preserves_open_state(tmp_path, monkeypatch):
    import time
    import trading.signal_state as signal_state_module

    monkeypatch.setattr(signal_state_module, "_RETENTION_DAYS", 90)
    monkeypatch.setattr(signal_state_module, "_RETENTION_MS", 90 * 24 * 60 * 60 * 1000)

    path = tmp_path / "signal_state.json"
    state = SignalState(str(path))
    now_ms = int(time.time() * 1000)
    old_ms = now_ms - 91 * 24 * 60 * 60 * 1000

    state._fired = [
        {"symbol": "OLD/USDT", "ts": old_ms},
        {"symbol": "NEW/USDT", "ts": now_ms},
    ]
    state._outcomes = [
        {"symbol": "OLD/USDT", "ts": old_ms, "pnl_usd": 1.0},
        {"symbol": "NEW/USDT", "ts": now_ms, "pnl_usd": 2.0},
    ]
    state._pending = {"pending-1": {"symbol": "BTC/USDT", "ts": old_ms}}
    state.open_paper_position(
        "BTC/USDT:USDT", "long", 100.0, 95.0,
        strategy="BeSight", tp=110.0, tp1=105.0, paper_mode=True,
    )

    loaded = SignalState(str(path))
    assert [item["symbol"] for item in loaded._fired] == ["NEW/USDT"]
    assert [item["symbol"] for item in loaded._outcomes] == ["NEW/USDT"]
    assert "pending-1" in loaded._pending
    assert "BTC/USDT:USDT||BeSight" in loaded._paper_positions
