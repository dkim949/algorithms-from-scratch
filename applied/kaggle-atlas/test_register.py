"""Check the frozen public inventory offline, including its access boundaries."""

import csv
from collections import Counter
from pathlib import Path
import unittest
from urllib.parse import urlsplit


class RegisterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with Path(__file__).with_name("register.csv").open(encoding="utf-8", newline="") as src:
            cls.rows = list(csv.DictReader(src))

    def test_inventory_and_priorities(self) -> None:
        self.assertEqual(len(self.rows), 39)
        self.assertEqual(len({r["id"] for r in self.rows}), 39)
        ranked = {int(r["rank"]): r["id"] for r in self.rows if r["rank"]}
        priorities = "supply modena evidence slots demand merl coupon tsp anchor nomiracl"
        self.assertEqual(ranked, dict(enumerate(priorities.split(), start=1)))
        self.assertEqual(sum(bool(r["rank"]) for r in self.rows), 10)
        self.assertEqual(Counter(r["repro"] for r in self.rows), {
            "fixture": 1, "prior_smoke": 3, "inspected": 3, "metadata": 7,
            "source_only": 11, "blocked": 9, "partial": 2, "plan": 2, "excluded": 1,
        })
        self.assertEqual([r["id"] for r in self.rows if r["repro"] == "fixture"], ["evidence"])
        self.assertEqual({r["id"] for r in self.rows if r["mode"] == "original"},
                         {"evidence", "coupon"})

    def test_public_fields_and_links(self) -> None:
        hosts = {
            "huggingface.co", "www.kaggle.com", "zenodo.org", "github.com",
            "raw.githubusercontent.com", "woods-benchmarks.github.io",
            "data.mendeley.com", "ai4f.org",
        }
        optional = {"rank", "related_url", "data_url", "rules_url"}
        required = "id name year eligibility mode source_url snapshot repro evidence rights next_action"
        self.assertEqual(sum(bool(r["rules_url"]) for r in self.rows), 23)
        for row in self.rows:
            with self.subTest(record=row["id"]):
                self.assertEqual(set(row), set(required.split()) | optional)
                self.assertEqual(row["snapshot"], "2026-12-12")
                for key, value in row.items():
                    if key not in optional:
                        self.assertTrue(value.strip())
                    if key.endswith("_url") and value:
                        url = urlsplit(value)
                        self.assertEqual(url.scheme, "https")
                        self.assertIn(url.netloc, hosts)
                        self.assertIn(url.query, {"", "select=enefit"})
                        self.assertFalse(url.fragment)
                if row["rules_url"]:
                    self.assertEqual(row["rules_url"], row["source_url"] + "/rules")
                    self.assertEqual(row["data_url"], row["source_url"] + "/data")


if __name__ == "__main__":
    unittest.main()
