"""Check the four daily publication windows without fetching or publishing data."""

import unittest
from datetime import datetime, timedelta

from update_slot import SHANGHAI, latest_slot, needs_update


class UpdateSlotTests(unittest.TestCase):
    def test_boundaries_and_chicago_clock_changes(self):
        for day, close_hour in [
            ("2026-03-08", 6), ("2026-03-09", 5),
            ("2026-11-01", 5), ("2026-11-02", 6),
        ]:
            midnight = datetime.fromisoformat(day).replace(tzinfo=SHANGHAI)
            previous = midnight - timedelta(hours=3, minutes=43)
            for hour, minute in [(2, 17), (close_hour, 12), (14, 17), (20, 17)]:
                target = midnight.replace(hour=hour, minute=minute)
                self.assertEqual(latest_slot(target - timedelta(seconds=1)), previous)
                self.assertEqual(latest_slot(target), target)
                previous = target

    def test_delayed_run_uses_latest_due_slot_and_skips_retries(self):
        now = datetime(2026, 12, 16, 8, 23, tzinfo=SHANGHAI)
        target = latest_slot(now)
        self.assertEqual(target, now.replace(hour=6, minute=12))
        status = dict(verified=True, fetchedAt="2026-12-15T22:11:59+00:00", observedAt=now.isoformat())
        self.assertTrue(needs_update(status, target))
        status["fetchedAt"] = target.isoformat()
        self.assertFalse(needs_update(status, target))
        status["fetchedAt"] = now.isoformat()
        self.assertFalse(needs_update(status, target))
        self.assertTrue(needs_update(status, latest_slot(now.replace(hour=14))))


if __name__ == "__main__":
    unittest.main()
