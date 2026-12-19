"""Unit tests for Bitget Classic hedge-mode order semantics.

These tests cover the non-obvious Classic V2 side/tradeSide contract and guard regressions.
"""
import os
import sys
import unittest

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from trading.connectors.bitget_conn import BitgetConnector


class BitgetHedgeOrderMappingTests(unittest.TestCase):
    def test_open_long(self):
        self.assertEqual(BitgetConnector._map_hedge_order("buy", "long"), ("buy", "open"))

    def test_close_long(self):
        self.assertEqual(BitgetConnector._map_hedge_order("sell", "long"), ("buy", "close"))

    def test_open_short(self):
        self.assertEqual(BitgetConnector._map_hedge_order("sell", "short"), ("sell", "open"))

    def test_close_short(self):
        self.assertEqual(BitgetConnector._map_hedge_order("buy", "short"), ("sell", "close"))

    def test_requires_position_side(self):
        with self.assertRaises(ValueError):
            BitgetConnector._map_hedge_order("buy", None)


if __name__ == "__main__":
    unittest.main()
