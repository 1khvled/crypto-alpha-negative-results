"""Regression test: flushing a buffer must preserve each row's snapshot round."""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd

import live_collector as lc


class CollectorTests(unittest.TestCase):
    def test_flush_preserves_distinct_snapshot_rounds(self):
        original = lc.FEATURE_DIR
        with tempfile.TemporaryDirectory() as temp:
            lc.FEATURE_DIR = Path(temp)
            buffer = [
                {"symbol": "AAA", "snapshot_round": 7, "fetch_time": time.time(), "mid": 1.0},
                {"symbol": "BBB", "snapshot_round": 8, "fetch_time": time.time(), "mid": 2.0},
            ]
            path = lc.flush(buffer, 8, 12345)
            self.assertEqual(path.name, "features_12345_000008.parquet")
            frame = pd.read_parquet(path)
            self.assertEqual(sorted(frame["snapshot_round"].tolist()), [7, 8])
            self.assertEqual(frame["symbol"].nunique(), 2)
        lc.FEATURE_DIR = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
