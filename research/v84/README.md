# V8.4 Cost 0.15R — research only
Exact native indicator/position logic frozen from 0c96fd4 (V8.3b). Cost gate: 2*(fee+slippage)*entry / abs(entry-stop) <= 0.15; no stop widening or extra entry signals. The native source is an internal dependency, not an offered fourth version.

Use the previously gathered public Bitget 5M archive, unpacked locally (four `*USDT-5m.json` files plus optional metadata.json). Run from repository root:
```sh
PYTHONPATH=app V84_DATA_DIR=/path/to/candles V84_OUTPUT_DIR=/tmp/v84-results python research/v84/run.py
```
Two separate flat $1000 windows: Oct 26–Nov 25 and Nov 25–Dec 25 2026, each ending at 09:00 UTC. Adverse-first intrabar, .06% fee + .01% slippage per side, modeled adverse funding, max 2, 20x, risk limit $5/0.5%, margin cap $20 and BTC/SOL same-side block. See selected-result.json for recorded original results. All costs are models; no exchange clients or orders. Not independently validated or deployed.
