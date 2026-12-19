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
