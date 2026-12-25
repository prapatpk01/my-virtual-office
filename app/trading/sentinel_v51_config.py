"""Active Momentum V5.1 PAPER and legacy-position identity constants."""
VERSION="MOMENTUM5.1"
MODULE="DONCHIAN_MOMENTUM"
TP1_R=1.50
TP2_R=2.50  # indicative net-RR reference only; no hard runner target
TP1_TRIM=.50
LOCK_R=.15
MIN_NET_RR=1.15
ENTRY_WINDOW_MS=90_000
POST_CLOSE_COOLDOWN_MINUTES=30
COOLDOWN_MS=POST_CLOSE_COOLDOWN_MINUTES*60_000
TIME_STOP_MS=48*3_600_000
# Exit-only recognition of positions which may have been opened before upgrade.
LEGACY_FIXED_MODULE="EMA_STRUCTURE_PULLBACK"
LEGACY_FIXED_VERSION="STRUCTURE6.0"
