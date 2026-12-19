from dataclasses import dataclass

from trading.strategies.independent_multi_strategy import Arbiter, _Module


@dataclass
class Candle:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 100.0


def flat_candles(count=20, price=100.0):
    return [
        Candle(i * 300_000, price, price + 0.4, price - 0.4, price)
        for i in range(count)
    ]


def test_arbiter_weights_follow_market_regime():
    arbiter = Arbiter()

    assert arbiter._module_weight("TREND", "TREND") > arbiter._module_weight("TREND", "RANGE")
    assert arbiter._module_weight("RANGE", "RANGE") > arbiter._module_weight("RANGE", "TREND")
    assert arbiter._module_weight("BREAKOUT", "EXPANSION") > arbiter._module_weight("BREAKOUT", "RANGE")


def test_explicit_structure_stop_is_rejected_when_outside_risk_envelope():
    module = _Module()
    ctx = {"c5": flat_candles(), "price": 100.0, "atr5": 1.0}

    # 5 points of structural risk exceeds the 2.2 ATR cap. The stop must not
    # be silently tightened because doing so would invalidate the setup.
    assert module.candidate(
        ctx, "long", 0.8, "TEST", "TEST_TRIGGER", 2.0, {}, stop=95.0
    ) is None


def test_explicit_structure_stop_is_preserved_when_valid():
    module = _Module()
    ctx = {"c5": flat_candles(), "price": 100.0, "atr5": 1.0}

    candidate = module.candidate(
        ctx, "long", 0.8, "TEST", "TEST_TRIGGER", 2.0, {}, stop=98.5
    )

    assert candidate is not None
    assert candidate["stop_loss"] == 98.5
    assert candidate["risk"] == 1.5
