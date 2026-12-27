"""Presentation-only brand and read-only /logic report."""
BRAND = "EMA Hybrid V4.1 TRI-CORE"
def name(bot):
    return BRAND if getattr(bot,"xau_paper_enabled",False) else "EMA Hybrid"

def logic_report(bot):
    from xau_paper_engine import m15_profile
    from primary_runtime import is_selective
    cfg=bot.cfg
    mode="PAPER" if cfg.paper else "LIVE"
    selective=is_selective(bot)
    xau=bool(getattr(bot,"xau_paper_enabled",False))
    m15=m15_profile()
    cooldown=getattr(bot,"_cooldown_seconds",1800)/60
    lines=[
        f"🧠 {name(bot)} — STRATEGY LOGIC",
        f"Mode: {mode} | {cfg.exchange_id.upper()}",
        f"Symbols: {', '.join(s.split('/')[0] for s in cfg.symbols)} | Max {cfg.max_positions} positions",
        "━━━━━━━━━━━━━━━━━━━━",
        "1️⃣ TREND HUNTER V2.2 | BTC / SOL / CL",
        "Context: BTC/SOL H1 EMA21/55; CL H2 EMA21/55.",
        "Entry: BTC/SOL M15; CL M30. EMA9/30/50 pullback + confirmed BOS in trend direction.",
        "Quality: ADX ≥18 (CL ≥22, CHOP ≤55); distance from EMA30 ≤0.9 ATR.",
        "Score ≥85: base setup + Dow, RSI14 momentum, Cost; Cost ≤0.20R.",
        "SL: 1.8 ATR(14). TH cooldown 3 closed bars after exit.",
        "Health review is advisory; no automatic health-based exit.",
        "",
        "2️⃣ EMA V3.1B | BTC / SOL / CL",
        "Context: H1 WMA10/20 direction, slope, DMI, ADX/CHOP regime (soft score).",
        "M15 EMA8/13 cross, pullback to EMA13/21 or 12-bar breakout.",
        "Score ≥80: trend + ROC9 + RVOL20 + location (structure/VP/OB) + trigger.",
        "Closed directional candle; anti-chase ≤1 ATR (breakout ≤1.2 ATR from EMA13), candle ≤1.8 ATR.",
        "Structural swing SL: 0.35–1.0% of entry, ≤2 ATR; breakout room ≥1.22R.",
        "Both engines: TP1 1.22R close 70%, SL → BE+0.15R, TP2 1.68R close 30%.",
        "Spread ≤min(0.1% price, 0.10R); estimated net RR ≥1.0; Cost ≤0.20R.",
        "",
        "3️⃣ XAU V1.1 | XAUUSDT only",
    ]
    if not xau:
        lines.append("DISABLED — no XAU strategy entries.")
    elif m15:
        lines += [
            "Context: H4 + H1 Dow HH/HL or LH/LL / confirmed BOS + Supertrend(10,3) agree.",
            "H1 ADX14 ≥20; CHOP14 ≤58.",
            "M15: EMA9/21, UTC daily VWAP and Fib 0.382–0.786 (2 of 3 must align); fresh FIB/VWAP/EMA trigger.",
            "SL: beyond last 4 M15 bars + 0.15 ATR buffer; floor 4.5 ATR, actual maximum 5 ATR.",
        ]
    else:
        lines += [
            "Context: H2 Dow/BOS + Supertrend(10,3); ADX14 ≥22, CHOP14 ≤55.",
            "H1: EMA9/21, UTC daily VWAP and Fib 0.382–0.786 (2 of 3), fresh trigger.",
            "SL: last 4 H1 bars + 0.15 ATR buffer; floor 2.5 ATR, actual maximum 3 ATR.",
        ]
    if xau:
        lines += [
            "Anti-chase ≤0.25 ATR; confirmed opposing-swing room ≥0.5R; Cost ≤0.20R.",
            "TP single 1.35R (100%); risk ≤0.25% equity including estimated cost; max 24h hold.",
            "Max 2 entries / 2 losses per UTC day; entries weekdays 08:00–19:00 UTC (17:00–04:00 KST).",
            "High-impact USD news ±30m blackout/exit; missing calendar blocks entry; Friday exit.",
            "MT5 XAUUSD signal-only is separate, no orders or PAPER stats.",
        ]
    lines += [
        "",
        "🛡 ROUTING & RISK",
        ("Selective: V2.2 priority; V3.1B requires strong TH support; opposing veto." if selective
         else "FIRST VALID: V2.2 and V3.1B independent. First valid setup enters; simultaneous → V2.2; no peer veto."),
        "One position per symbol, shared slots; closed candles only, fresh quote and sufficient margin.",
        f"Margin cap {cfg.margin_per_position_usd:.2f} USDT/position | x{cfg.leverage} | Cooldown {cooldown:g} min after exit.",
        "Crypto 24/7; commodities session 24/5; position protection continues 24/7.",
        "PAPER only — no real orders. /mode | /positions | /stats",
    ]
    return "\n".join(lines)
