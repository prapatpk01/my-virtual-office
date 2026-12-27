# XAU CHALLENGE V1.1 — SIGNAL ONLY (research/demo)
Separate from EMA Hybrid V2.2/V3.1B, configured default enabled but **WAIT_XAUUSD_FEED** until a verified, owner-configured spot XAUUSD feed is available. No orders, positions, risk sizing, account margin, trade journal or stats integration; the trading client is never passed to the isolated scanner. /xausignal displays readiness. Closed M15 checks every 30 seconds during the first 3 minutes after each 15m close, no stale alerts. No trade state; 30-minute *alert* cooldown and four alert maximum UTC day, user must manage actual positions / two losing trades / account rules manually. News blackout ±30 minutes, session 08–19 UTC. No orders ever, reference price and gross TP 1.35R, user verifies broker quote and recomputes TP, not an assurance of profitability. V1.1 historical results were weak on independent earlier data, demo evaluation only.

## Data configuration (no proxy, no paid service added)
- XAU_CHALLENGE_SIGNAL_ENABLED=true (default)
- XAU_CHALLENGE_FEED_URL=<owner-approved HTTPS market data endpoint, GET only>; omitted by default.
- XAU_CHALLENGE_FEED_TOKEN=<optional read-only authorization token in Railway Variables only>; no credentials in Git or logs.
The MT5 provider must actually supply these data. Do not set Bitget USDT futures or a stale screenshot as the spot USD provider. No default third-party paid provider. The endpoint must provide actual recent spot XAU/USD mid OHLC, tick or real traded volume, bid/ask, quote timestamps, and verified USD high-impact economic calendar. No credentials for MT5 orders are needed. Market data API must be read-only, and redirect refused. Provider-specific integration is pending because no MT5 broker/feed URL or authorization was supplied. A test payload is not a real feed.

JSON contract (schema illustrative; not a live quote):
```json
{
  "instrument":"XAUUSD",
  "venue":"broker name",
  "price_basis":"mid",
  "volume_kind":"tick",
  "market_open":true,
  "quote":{"time":"2026-12-28T08:00:05Z","bid":3600.0,"ask":3600.4},
  "m15":[
    {"time":"2026-12-28T07:45:00Z","complete":true,"open":3600.0,"high":3602.0,"low":3599.0,"close":3600.2,"volume":350}
  ],
  "calendar":{"checked_at":"2026-12-28T07:50:00Z","valid_from":"2026-12-28T00:00:00Z","valid_until":"2026-12-29T00:00:00Z","events":[{"currency":"USD","impact":"high","time":"2026-12-28T13:30:00Z"}]}
}
```
m15 must actually contain >=800 and <=5000 strictly increasing, *completed* UTC bar-open timestamps aligned to 15 minutes; preferably 1600 bars. Last completed candle must match latest closed UTC slot; uninterrupted current UTC-session data required for VWAP. Quote maximum age 90s. Calendar verified/updated within 24h, covers ±30m. Unknown or stale source/quote/news/volume blocks signals. No synthetic equal-volume substitution.

## Logic
Frozen research preset #200. H1 confirmed Dow HH/HL or LH/LL or recent confirmed BOS and Supertrend(10,3) agreeing, ADX14>=22, CHOP14<=55. M15 confirmed directional swing Fib retrace .382–.786 touched within last five bars, EMA9/21 alignment OR correct side of UTC-session VWAP, directional EMA9 reclaim/rejection or prior-bar break. SL last 4 closed bar extreme +0.15 ATR buffer, minimum 1.25 ATR from signal; actual estimated entry risk .8–2.5ATR, cost<=.10R, nearest opposing confirmed H1 swing at least .5R away, no chase >.25ATR. Reference entry is executable-side quote with assumed .10 USD/oz adverse allowance. Single TP1.35R from reference entry. No market orders.

Tests: deterministic feature parity against 14 recent-30-day historical trades from the public spot test archive (entry/SL/TP match), synthetic contract/gates, alert dedup/restart, no order/position journal and existing EMA integration tests. Runtime alert rate differs from sim's position-based cooldown because manual MT5 fills/exits are not accessible.
