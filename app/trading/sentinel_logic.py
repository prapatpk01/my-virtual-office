"""Operator-facing read-only summary of the active Sentinel V5.2 PAPER policy."""
from . import sentinel_v51_config as cfg
from .strategies import sentinel_momentum_runner_v5 as donchian
from .strategies import sentinel_momentum_runner_v51 as quality


def render_logic(config):
    """Describe the resolved startup policy, without querying market/account state."""
    if config.get("sentinel_display_version") != cfg.ACTIVE_VERSION or not config.get("paper"):
        return "⚠️ Sentinel V5.2 PAPER strategy summary unavailable for this configuration."
    symbols = ", ".join(config["symbols"])
    # These are effective caps, not the caller's unbounded environment variables.
    slots = min(2, int(config["max_positions"]))
    leverage = min(20, int(config["leverage"]))
    version = cfg.ACTIVE_VERSION.removeprefix("MOMENTUM")
    session = (
        f"New commodities: FX weekly gate, Sunday {config['fx_early_open_hours']:g}h before "
        f"{config['fx_market_open_hour']:02d}:00 NY → Friday {config['fx_market_close_hour']:02d}:00 NY "
        "(DST and configured holidays respected). BTC/SOL 24/7."
        if config.get("fx_sleep_mode", True)
        else "FX weekly entry gate disabled by runtime configuration."
    )
    return "\n".join((
        f"🤖 SENTINEL V{version} — STRATEGY LOGIC (PAPER)",
        f"Bitget USDT-M Futures | {str(config.get('margin_mode', 'cross')).upper()} margin | Hedge",
        f"Symbols: {symbols}",
        "",
        "1️⃣ DONCHIAN MOMENTUM — H1 / H4",
        f"• Fresh closed H1 breakout of previous {donchian.LOOKBACK} H1 highs/lows (current bar excluded).",
        "• H4 EMA20 direction + slope ≥0.15 ATR (short ≤−0.15); opposite H4 blocks, neutral allowed.",
        f"• H1 ADX{quality.ADX_PERIOD} ≥{quality.ADX_MIN:g} OR RVOL{quality.RVOL_PERIOD} ≥{quality.RVOL_MIN:g} (prior volume bars).",
        "• H1/H4 shock ≤3.5× prior ATR; breakout extension ≤0.75 ATR.",
        "• SL: max(1.5× prior H1 ATR, last 3 H1 swing with 0.15 ATR buffer).",
        "",
        "2️⃣ EMA/FIB PULLBACK — M15 / H1",
        "• H1 EMA20/50 + close vs EMA20 determines direction.",
        "• M15 EMA10/50/200; confirmed swing (3 right bars), Fib 0.618–0.786 retest near EMA200 within 0.5 ATR (last 5 M15 bars), fresh EMA10 reclaim and directional candle.",
        "• M15/H1 shock ≤3.5× ATR, positive volume/ATR; data gaps or stale bars wait.",
        "• SL: max(1.5× M15 ATR, 0.75× H1 ATR, last 3 M15 swing with 0.15 ATR buffer).",
        f"• Fib modeled round-trip cost ≤{cfg.FIB_COST_MAX:.2f}R.",
        "",
        "⚖️ ENTRY / VETO",
        f"• One valid module can enter; opposite simultaneous candidates veto; same side → Donchian priority. Donchian only at H1 close; Fib at M15 close. {cfg.ENTRY_WINDOW_MS//1000}s closed-candle window.",
        f"• Marketable limit + actual quote/risk revalidation; entry gap ≤0.5 ATR; both SL distance ≤{donchian.RISK_LIMIT*100:g}% and indicative net RR ≥{cfg.MIN_NET_RR:.2f}.",
        "",
        "🎯 SHARED EXIT / RISK",
        f"• TP1 {cfg.TP1_R:g}R ({cfg.TP1_TRIM*100:g}%); SL → BE+{cfg.LOCK_R:g}R; remaining Chandelier H1 (22/3 ATR), stop only tightens.",
        f"• {cfg.TP2_R:g}R is a net-RR reference only, not a fixed TP2. Before TP1, exit after {cfg.TIME_STOP_MS//3_600_000}h if current R <0.5.",
        f"• Risk ≤0.5% equity incl. costs; margin ≤$20; leverage ≤x{leverage}; max {slots} positions, one per symbol. Daily loss gate 2%; no concurrent BTC/SOL same-direction exposure.",
        f"• Full-close cooldown {cfg.POST_CLOSE_COOLDOWN_MINUTES} min per symbol + new eligible bar; account/drawdown and losing-streak guard.",
        "",
        "⏱ SESSION / CADENCE",
        session,
        f"Closed candle scans M15/H1, execution poll {config['interval']}s; open positions continue management through session closure.",
        "Only these two modules open new V5.2 positions; prior modules are retired for entries (legacy positions retain original exit rules).",
        "Read-only settings summary. No orders or parameter changes.",
    ))
