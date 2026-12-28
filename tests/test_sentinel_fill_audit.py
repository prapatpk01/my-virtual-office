"""Offline-only tests: no credentials, network or trading connector."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from trading.sentinel_fill_audit import audit_fill_evidence


def fill(fid="a", qty="0.4", price="100", **extra):
    data = dict(order_id="order-1", symbol="SOL/USDT:USDT", position_side="long",
                fill_id=fid, quantity=qty, price=price, fee="0.01", fee_currency="USDT")
    data.update(extra)
    return data


def audit(rows, **extra):
    args = dict(order_id="order-1", symbol="SOL/USDT:USDT", side="long",
                expected_qty="1", fills=rows)
    args.update(extra)
    return audit_fill_evidence(**args)


class FillAuditTests(unittest.TestCase):
    def test_weighted_actual_fill_and_fee(self):
        result = audit([fill(), fill("b", "0.6", "110")])
        self.assertEqual(result["status"], "MATCHED_EVIDENCE")
        self.assertEqual(result["avg_price"], "106")
        self.assertEqual(result["fees"], {"USDT": "0.02"})

    def test_partial_not_confirmed(self):
        self.assertIn("PARTIAL_QUANTITY", audit([fill()])["issues"])

    def test_unknown_after_restart(self):
        self.assertIn("UNRESOLVED_ORDER", audit([], pending=True)["issues"])

    def test_duplicate_fill_does_not_double_count(self):
        result = audit([fill(), fill(), fill("b", "0.6")])
        self.assertEqual(result["status"], "MATCHED_EVIDENCE")

    def test_conflicting_duplicate(self):
        result = audit([fill(), fill(price="110"), fill("b", "0.6")])
        self.assertIn("CONFLICTING_DUPLICATE", result["issues"])

    def test_wrong_side_and_unrelated_order(self):
        result = audit([fill(position_side="short"), fill(order_id="other")])
        self.assertIn("IDENTITY_MISMATCH", result["issues"])
        self.assertIn("NO_CONFIRMED_FILL_EVIDENCE", result["issues"])

    def test_invalid_numeric_input(self):
        self.assertIn("INCOMPLETE_FILL", audit([fill(price="NaN")])["issues"])

    def test_excess_quantity(self):
        self.assertIn("EXCESS_QUANTITY", audit([fill(qty="1.1")])["issues"])

    def test_currency_not_combined(self):
        result = audit([fill(), fill("b", "0.6", fee_currency="BGB")])
        self.assertEqual(result["fees"], {"USDT": "0.01", "BGB": "0.01"})


if __name__ == "__main__":
    unittest.main()
