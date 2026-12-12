"""Offline checks for the two queries, result contract and Hub download limits."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import hub
import lab
from queries import ENGINES


class QueryTest(unittest.TestCase):
    def test_all_tools(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "birds.parquet"
            lab._fixture(path, 1)
            lab._inspect(path, 8)
            for name in ENGINES:
                for case, expected in lab._answers(False, 1).items():
                    with self.subTest(tool=name, case=case):
                        lab._run(name, case, path, expected, 0, False)

    def test_empty_scan_and_missing_mean(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "birds.parquet"
            pq.write_table(pa.table({
                "species": ["Gentoo"], "body_mass_g": pa.array([None], type=pa.float64())
            }), path)
            for name in ENGINES:
                with self.subTest(tool=name):
                    lab._run(name, "scan", path, [], 0, False)
                    expected = [("extra", 1, 0, None), ("panel", 1, 0, None)]
                    lab._run(name, "join", path, expected, 0, False)

    def test_result_contract(self) -> None:
        expected = [(None, 2, 1, 5000.0)]
        lab._check([(None, 2, 1, 5000.0 + 1e-10)], expected)
        for wrong in [
            [], expected * 2, [("None", 2, 1, 5000.0)], [(None, 2.0, 1, 5000.0)],
            [(None, 2, 2, 5000.0)], [(None, 2, 1, 5000)], [(None, 2, 1, 5000.1)],
        ]:
            with self.subTest(rows=wrong), self.assertRaises((AssertionError, ValueError)):
                lab._check(wrong, expected)


class HubTest(unittest.TestCase):
    def test_metadata_limit(self) -> None:
        with patch("hub.urlopen") as request:
            response = request.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b"x" * 32768
            with self.assertRaisesRegex(ValueError, "32 KiB"):
                hub.fetch()
            response.read.assert_called_once_with(32768)

    def test_reject_drift_before_parsing(self) -> None:
        public = dict(id=hub.DATASET, gated=False, private=False, disabled=False)
        card = dict(public, sha=hub.SOURCE, cardData={"license": "cc0-1.0"})
        shard = dict(rfilename=hub.SHARD, size=hub.SIZE, lfs=dict(size=hub.SIZE, sha256=hub.SHA256))
        conversion = dict(public, sha=hub.CONVERSION, siblings=[shard])
        for bad in [dict(card, sha="main"), dict(card, cardData={"license": "unknown"})]:
            with patch("hub._read", return_value=json.dumps(bad).encode()) as read:
                with self.assertRaises(ValueError):
                    hub.fetch()
                self.assertEqual(read.call_count, 1)
        for size in (hub.SIZE - 1, hub.SIZE, hub.SIZE + 1):
            replies = [json.dumps(card).encode(), json.dumps(conversion).encode(), bytes(size)]
            with patch("hub._read", side_effect=replies) as read:
                with self.assertRaisesRegex(ValueError, "Downloaded bytes"):
                    hub.fetch()
                self.assertEqual(read.call_args.args[1], hub.SIZE + 1)


if __name__ == "__main__":
    unittest.main()
