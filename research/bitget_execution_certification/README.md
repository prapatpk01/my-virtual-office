# Bitget Execution Certification (DEMO only) — Adaptive & EMA Hybrid
Separate, non-production test harness for Bitget Classic USDT futures API. It does not change Railway variables, send REAL orders, read production credentials, select a trade signal, or add a trading worker. Production bots remain PAPER.

## Trial mandate
- Two entry attempts per bot (four attempts total). Rejected/unknown attempts consume a slot; cannot safely retry ambiguous response.
- One globally unresolved lifecycle at a time. Each bot uses dedicated Demo credentials; SQLite journal shared. Do not delete the journal to bypass count.
- Reserve durable unique clientOid before submission. On timeout, reconcile with GET order detail by clientOid; never blindly resend POST.
- Exchange ack is not a fill. Verify filled volume and native position TP/SL IDs and prices; no new entry while unprotected or pending/unknown.
- Verify full close using unique account position-history record matching symbol, direction, start and complete quantity plus fresh zero-positions/zero-normal-orders/zero-trigger-plans snapshot. Partial close never counts.
- Demo test only: operator chooses explicit plan and confirms DEMO-ONLY; no signal selection or recommendation. Position mode/margin mode read/validated rather than altered. Uses isolated mode for certification. Crossed configuration, strategy-specific partial TP, trailing-stop and actual restart recovery still need real demo certification.
- Signed request fixed to HTTPS Bitget host with paptrading=1 on all requests, exact allowlisted GET endpoints and POST place-order only. REAL transport explicitly rejected. Dedicated Demo variables must not reuse production exchange keys.

## Before using
Create fresh Bitget Classic Demo API keys for the two demo accounts and configure each demo market's hedge + isolated mode directly in Bitget. Keep keys private; do not paste into chat, GitHub, or production bot vars. Prepare a private env containing BITGET_TRIAL_MODE=DEMO plus BITGET_TRIAL_ADAPTIVE_DEMO_API_KEY / API_SECRET / API_PASSPHRASE and BITGET_TRIAL_EMA_DEMO_API_KEY / API_SECRET / API_PASSPHRASE. The code does not read those values from the production bot.

## Offline checks
python -m unittest -v test_demo_execution.py — synthetic transport only. 14 passed, including four rounds, two attempts/bot, one globally unresolved, unknown entry/close after restart, partial close, no protection, wrong mode, fixed header, endpoint restrictions and unique confirmed close.
CLI python cli.py --help describes DEMO-only commands. No real execution or live readiness has been tested or certified.
API docs:
https://www.bitget.com/docs/classic/demo-trading/rest-api
https://www.bitget.com/docs/catalog/classic-contract-trade/classic-contract-trade
https://www.bitget.com/docs/catalog/classic-contract-position/classic-contract-position
https://www.bitget.com/docs/catalog/classic-contract-account/classic-contract-account

Production history verification works via Telegram /livecheck, /livehistory, /livefills, /liveorders; those are REAL GET-only reports from each configured production key. If the owner submits orders in the exchange app, compare returned order, fill, protection and closed history via these read-only reports. No real order should be routed through this demo harness.
