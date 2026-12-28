"""Offline-only tests: no credentials, network or trading connector."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from trading.sentinel_fill_audit import audit_fill_evidence, audit_position_snapshot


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

    def test_invalid_identity_or_fee_currency(self):
        self.assertIn("INCOMPLETE_FILL", audit([fill(fill_id=[])])["issues"])
        self.assertIn("INCOMPLETE_FILL", audit([fill(fee_currency={})])["issues"])

    def test_excess_quantity(self):
        self.assertIn("EXCESS_QUANTITY", audit([fill(qty="1.1")])["issues"])

    def test_currency_not_combined(self):
        result = audit([fill(), fill("b", "0.6", fee_currency="BGB")])
        self.assertEqual(result["fees"], {"USDT": "0.01", "BGB": "0.01"})


class PositionSnapshotTests(unittest.TestCase):
    def snapshot(self, *, remaining="0.5", close_orders=None, fills=None, side="long"):
        if close_orders is None:
            close_orders = [dict(order_id="close-1", quantity="0.5")]
        if fills is None:
            fills = [fill("entry", "1", position_side=side),
                     fill("exit1", "0.5", "105", order_id="close-1", position_side=side)]
        return audit_position_snapshot(symbol="SOL/USDT:USDT", side=side,
                    entry_order=dict(order_id="order-1", quantity="1"),
                    close_orders=close_orders, fills=fills, observed_remaining=remaining)

    def test_partial_close_and_restart_both_sides(self):
        for side in ("long", "short"):
            with self.subTest(side=side):
                result = self.snapshot(side=side)
                self.assertEqual(result["status"], "MATCHED_EVIDENCE")
                self.assertEqual(result["calculated_remaining"], "0.5")

    def test_full_close_after_partial(self):
        result = self.snapshot(remaining="0", close_orders=[
            dict(order_id="close-1", quantity="0.5"), dict(order_id="close-2", quantity="0.5")],
            fills=[fill("e", "1"), fill("c1", "0.5", order_id="close-1"),
                   fill("c2", "0.5", order_id="close-2")])
        self.assertEqual(result["status"], "MATCHED_EVIDENCE")
        self.assertEqual(result["calculated_remaining"], "0.0")

    def test_restart_mismatch(self):
        self.assertIn("RESTART_QUANTITY_MISMATCH", self.snapshot(remaining="1")["issues"])

    def test_uncertain_close(self):
        result = self.snapshot(close_orders=[dict(order_id="close-1", quantity="0.5", pending=True)])
        self.assertIn("close-1:UNRESOLVED_ORDER", result["issues"])

    def test_duplicate_order_id(self):
        result = self.snapshot(close_orders=[dict(order_id="order-1", quantity="0.5")])
        self.assertIn("DUPLICATE_ORDER_ID", result["issues"])

    def test_reused_fill_id_across_orders(self):
        result = self.snapshot(fills=[fill("same", "1"), fill("same", "0.5", order_id="close-1")])
        self.assertIn("FILL_ID_REUSED_ACROSS_ORDERS", result["issues"])

    def test_close_exceeds_entry(self):
        result = self.snapshot(remaining="0", close_orders=[dict(order_id="close-1", quantity="1.5")],
                               fills=[fill("e", "1"), fill("c", "1.5", order_id="close-1")])
        self.assertIn("CLOSE_EXCEEDS_ENTRY", result["issues"])

    def test_malformed_receipt(self):
        self.assertIn("MALFORMED_FILL", self.snapshot(fills=[None])["issues"])


if __name__ == "__main__":
    unittest.main()
